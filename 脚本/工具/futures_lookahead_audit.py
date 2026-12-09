"""期货策略的**未来数据专项审计** —— 70% 月胜率是怎么来的?

## 用户的质疑

> "为什么胜率这么高, 用了未来数据吗"

这是一个必须正面回答的问题。70% 的月胜率在**任何**策略上都是异常高的
(随机策略的月胜率通常在 50%~55%)。三种可能:
  A. 信号真有信息 (但那也该是"高胜率 + 高赔率"才对, 而本策略赔率很薄)
  B. 口径问题 —— "月胜率"算的不是我以为的那个东西
  C. 未来数据泄漏

## 本脚本做四个独立检验

### 检验 1: 随机对照的**月胜率** (不是夏普)

`futures_robustness.py` 的随机对照只比了夏普。这里补上**月胜率** ——
如果随机信号的月胜率也有 70%, 那"高胜率"根本不是信号带来的。

### 检验 2: 前视探针 (lookahead probe)

把信号整体**向前挪 1 天 / 2 天 / 5 天** (即用 T+1 的信号去做 T 的决策)。
如果策略对"错位"完全不敏感, 说明它根本没有从当天的价格里取信息,
胜率来自别处 (比如结构性的低相关或口径)。
反之, 如果错位后表现明显变差, 说明信号确实在用当天的信息。

### 检验 3: 信号与未来收益的 IC 时序

用信号在 T 的取值, 对 T+1 的**横截面**收益算 IC, 逐年看。
如果某一年 IC 高得离谱 (远超 0.1), 要怀疑。

### 检验 4: 随机信号下的月胜率分布 + "胜率是否只是低频"

把月收益按"连续上涨月"检查 —— 70% 月胜率如果来自"每月小赚一点"的结构,
那和"少数月份大赚"是两种完全不同的东西, 资金规划含义也不同。

## 输出

`reports/futures/lookahead_audit.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quantlab.futures.futures_backtest import Portfolio, evaluate  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402


def monthly(net: pd.Series) -> pd.Series:
    """月度收益 —— **必须与 futures_backtest.monthly_table 同口径**:
    月内日收益连乘 (prod), 不是取最后一个交易日的净值。

    ⚠️ 口径不一致会让"月胜率"从 70% 变成 65.5% —— 差别很大, 容易误判。
    """
    if net is None or net.empty:
        return pd.Series(dtype=float)
    return net.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()


# 与主回测一致的配置 (futures_backtest.py 的 DEFAULT 配置)
CFG = {
    "target_vol": 0.10, "vol_window": 60, "rebalance": "D",
    "hysteresis": 0.005, "smooth_halflife": 10.0,
    "budget": {"trend": 0.50, "basis": 0.50, "skew": 0.0},
    "long_only": False, "cost_bps": 3.0,
}


def build(eng, sigs, cfg=None):
    """信号 -> 权重 -> 收益 (复用主回测的 Portfolio, 保证同源)。"""
    c = cfg or CFG
    pf = Portfolio(
        eng, target_vol=c["target_vol"], vol_window=c["vol_window"],
        rebalance=c["rebalance"], hysteresis=c["hysteresis"],
        smooth_halflife=c["smooth_halflife"], family_budget=c["budget"],
        long_only=c.get("long_only", False), cost_bps=c["cost_bps"],
    )
    return pf.run(sigs)

FUT = ROOT / "reports" / "futures"


def win_rate(net: pd.Series) -> float:
    """月胜率 (月度收益 > 0 的比例)。"""
    m = monthly(net)
    if m.empty:
        return float("nan")
    return float((m > 0).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20241124)
    args = ap.parse_args()
    t0 = time.time()

    print("加载引擎与信号 ...", flush=True)
    eng = SignalEngine()
    sigs = eng.build_all()
    cfg = CFG
    res = build(eng, sigs, cfg)
    net, gross = res["net"], res["gross"]
    real_sharpe = evaluate(net, gross, res["turnover"], "")["sharpe"]
    real_win = win_rate(net)
    m = monthly(net)
    print(f"真实策略: 夏普 {real_sharpe:.3f} | 月胜率 {real_win:.2%} | "
          f"月数 {m.size}")

    out = {"真实夏普": real_sharpe, "真实月胜率": real_win,
           "月收益统计": {
               "均值": float(m.mean()), "中位": float(m.median()),
               "std": float(m.std(ddof=1)),
               "最好": float(m.max()), "最差": float(m.min()),
               "偏度": float(m.skew()), "峰度": float(m.kurtosis()),
           }}

    # ══ 检验 1: 随机对照的月胜率 ══
    print(f"\n{'='*80}\n检验 1: 随机信号对照 (打乱品种标签, n={args.n_random})\n{'='*80}",
          flush=True)
    rng = np.random.default_rng(args.seed)
    names = list(sigs.keys())
    wins, sharpes = [], []
    for i in range(args.n_random):
        perm_sigs = {}
        for nm in names:
            s = sigs[nm]
            perm = rng.permutation(len(s.columns))
            s2 = s.iloc[:, perm].copy()
            s2.columns = s.columns
            perm_sigs[nm] = s2
        try:
            r = build(eng, perm_sigs, cfg)
        except SystemExit:
            continue
        e = evaluate(r["net"], r["gross"], r["turnover"], "")
        if e.get("sharpe") is not None and np.isfinite(e["sharpe"]):
            sharpes.append(e["sharpe"])
            wins.append(win_rate(r["net"]))
        if (i + 1) % 20 == 0:
            print(f"  进度 {i+1}/{args.n_random}", flush=True)
    w = np.array(wins); s = np.array(sharpes)
    print(f"  随机组 (n={len(w)}):")
    print(f"    月胜率: 均值 {w.mean():.2%} ± {w.std(ddof=1):.2%} | "
          f"95%分位 {np.percentile(w,95):.2%} | 最大 {w.max():.2%}")
    print(f"    夏普:   均值 {s.mean():.3f} ± {s.std(ddof=1):.3f} | "
          f"95%分位 {np.percentile(s,95):.3f}")
    pct_w = float((w < real_win).mean())
    pct_s = float((s < real_sharpe).mean())
    print(f"  → 真实策略 月胜率分位 {pct_w:.1%} | 夏普分位 {pct_s:.1%}")
    out["随机对照"] = {"n": len(w), "月胜率均值": float(w.mean()),
                       "月胜率std": float(w.std(ddof=1)),
                       "月胜率95分位": float(np.percentile(w, 95)),
                       "真实月胜率分位": pct_w,
                       "夏普均值": float(s.mean()),
                       "真实夏普分位": pct_s}

    # ══ 检验 1b: 完全随机的 iid 信号 (更狠的对照) ══
    print(f"\n{'='*80}\n检验 1b: 完全随机 iid 信号 (与价格毫无关系, n={args.n_random})\n{'='*80}",
          flush=True)
    iid_wins, iid_sh = [], []
    for i in range(args.n_random):
        rs = {}
        for nm, s_ in sigs.items():
            a = rng.standard_normal(s_.shape)
            a[np.isnan(s_.to_numpy())] = np.nan
            rs[nm] = pd.DataFrame(a, index=s_.index, columns=s_.columns)
        try:
            r2 = build(eng, rs, cfg)
        except SystemExit:
            continue
        e2 = evaluate(r2["net"], r2["gross"], r2["turnover"], "")
        if e2.get("sharpe") is not None and np.isfinite(e2["sharpe"]):
            iid_sh.append(e2["sharpe"])
            iid_wins.append(win_rate(r2["net"]))
    iw = np.array(iid_wins); ish = np.array(iid_sh)
    print(f"  随机 iid (n={len(iw)}): 月胜率 均值 {iw.mean():.2%} ± {iw.std(ddof=1):.2%} "
          f"| 95%分位 {np.percentile(iw,95):.2%} | 最大 {iw.max():.2%}")
    print(f"  夏普 均值 {ish.mean():.3f} ± {ish.std(ddof=1):.3f} "
          f"| 95%分位 {np.percentile(ish,95):.3f}")
    print(f"  → 真实策略 月胜率分位 {float((iw < real_win).mean()):.1%} | "
          f"夏普分位 {float((ish < real_sharpe).mean()):.1%}")
    out["随机iid对照"] = {"n": len(iw), "月胜率均值": float(iw.mean()),
                          "月胜率std": float(iw.std(ddof=1)),
                          "月胜率95分位": float(np.percentile(iw, 95)),
                          "月胜率最小": float(iw.min()),
                          "真实月胜率分位": float((iw < real_win).mean()),
                          "夏普均值": float(ish.mean()),
                          "真实夏普分位": float((ish < real_sharpe).mean())}

    # ══ 检验 2: 前视探针 ══
    print(f"\n{'='*80}\n检验 2: 前视探针 (把信号向前挪 k 天)\n{'='*80}", flush=True)
    print("  挪动后若表现**明显变差**, 说明信号确实在用当天的信息 (正常);")
    print("  若**完全不变**, 说明它没在用当天价格, 胜率来自别处。")
    probe = []
    for k in (-5, -2, -1, 0, 1, 2, 5):
        shifted = {}
        for nm, s_ in sigs.items():
            if k == 0:
                shifted[nm] = s_
            elif k > 0:
                # 用 T+k 的信号做 T 的决策 → **未来数据** (若表现变好 = 泄漏)
                shifted[nm] = s_.shift(-k)
            else:
                shifted[nm] = s_.shift(-k)   # 过去的数据 (信息更少)
        try:
            r = build(eng, shifted, cfg)
            e = evaluate(r["net"], r["gross"], r["turnover"], "")
            wr = win_rate(r["net"])
            probe.append({"shift": k, "夏普": e.get("sharpe"), "月胜率": wr})
            tag = "← 真实" if k == 0 else ("(用未来)" if k > 0 else "(用更过去)")
            print(f"  shift {k:+3d} {tag:<10} 夏普 {e.get('sharpe', float('nan')):+.3f} | "
                  f"月胜率 {wr:.2%}")
        except SystemExit:
            print(f"  shift {k:+3d}: 失败")
    out["前视探针"] = probe

    # ══ 检验 3: 信号的横截面 IC 时序 ══
    print(f"\n{'='*80}\n检验 3: 信号 → 未来收益 的横截面 IC (逐年)\n{'='*80}", flush=True)
    ic_rows = []
    for nm, s_ in sigs.items():
        if s_.empty:
            continue
        # 未来 1 日收益 (复权价)
        fwd = eng.close.shift(-1) / eng.close - 1.0
        # 逐日截面 IC
        for d in s_.index:
            pass
        # 向量化: 逐行算 corr
        ics = []
        for d in s_.index:
            a = s_.loc[d]
            b = fwd.loc[d] if d in fwd.index else None
            if b is None:
                continue
            m_ = pd.concat([a, b], axis=1).dropna()
            if len(m_) < 10:
                continue
            ics.append((d, m_.iloc[:, 0].corr(m_.iloc[:, 1])))
        if not ics:
            continue
        icdf = pd.DataFrame(ics, columns=["date", "ic"]).set_index("date")
        icdf["y"] = icdf.index.year
        yr = icdf.groupby("y").agg(ic_mean=("ic", "mean"), n=("ic", "count"))
        print(f"\n  {nm}:")
        for y, row in yr.iterrows():
            print(f"    {y}: IC {float(row['ic_mean']):+.4f} (n={int(row['n'])})")
        ic_rows.append({"signal": nm, "逐年": {
            int(y): float(r["ic_mean"]) for y, r in yr.iterrows()}})
    out["IC逐年"] = ic_rows

    # ══ 检验 3b: 同日相关性的**传导链** (关键) ══
    print(f"\n{'='*80}\n检验 3b: 同日相关性的传导链 (信号层有泄漏? 进 P&L 了吗?)\n{'='*80}",
          flush=True)
    print("  用户猜测: '用了本日的因子预测本日的价格' —— 部分成立, 但要看是否传导到 P&L。")
    print("  引擎时点链: signal[t]→target[t]→held[t]=target[t-2]→spot[t]=held[t]*ret[t]")

    def daily_corr(a_df, b_df):
        vals = []
        for d in a_df.index:
            a = a_df.loc[d]
            b = b_df.loc[d] if d in b_df.index else None
            if b is None:
                continue
            m_ = pd.concat([a, b], axis=1).dropna()
            if len(m_) < 10:
                continue
            vals.append(m_.iloc[:, 0].corr(m_.iloc[:, 1]))
        return float(np.nanmean(vals)) if vals else float("nan")

    held = res["held_weights"]
    ret = eng.ret
    chain = {
        "corr(sig[t], ret[t])": daily_corr(res["signal"], ret),
        "corr(held[t], ret[t])": daily_corr(held, ret),
        "corr(sig[t], ret[t+1])": daily_corr(res["signal"], ret.shift(-1)),
        "corr(held[t], ret[t+1])": daily_corr(held, ret.shift(-1)),
    }
    for k, v in chain.items():
        print(f"    {k:<28} = {v:+.5f}")
    print("  → corr(held[t], ret[t]) ≈ 0 说明泄漏**没进 P&L** (2 日滞后抵消)")
    out["传导链"] = chain

    # ══ 检验 3c: 逐信号定位同日相关性 ══
    print(f"\n  逐信号定位 (哪些信号与当日收益高度相关):")
    print(f"    {'信号':<24} {'corr(sig[t],ret[t])':>20} {'corr(sig[t],ret[t+1])':>22} {'比值':>8}")
    sig_leak = []
    for nm, s_ in sigs.items():
        if s_.empty:
            continue
        c0 = daily_corr(s_, ret)
        c1 = daily_corr(s_, ret.shift(-1))
        ratio = c0 / c1 if abs(c1) > 1e-9 else float("nan")
        flag = "  ⚠️" if (ratio > 1.5 and abs(c0) > 0.02) else ""
        print(f"    {nm:<24} {c0:>+20.5f} {c1:>+22.5f} {ratio:>8.2f}{flag}")
        sig_leak.append({"signal": nm, "同日相关": c0, "次日相关": c1, "比值": ratio})
    out["逐信号同日相关"] = sig_leak

    # ══ 检验 3d: carry 与 spot 的重复计算 ══
    print(f"\n{'='*80}\n检验 3d: carry 与 spot 是否重复计算\n{'='*80}", flush=True)
    # 用更接近实盘的 carry_event (只在换月瞬间兑现) 替换逐日计提的 carry_daily
    orig_carry = eng.carry_daily
    ce_path = ROOT / "data" / "futures_cn_1d" / "panel" / "continuous.csv"
    if ce_path.exists():
        cont = pd.read_csv(ce_path, parse_dates=["date"])
        ce = cont.pivot_table(index="date", columns="stem",
                               values="carry_event", aggfunc="sum").fillna(0.0)
        ce.index = pd.to_datetime(ce.index)
        eng.carry_daily = ce.reindex(orig_carry.index).fillna(0.0)
        r_ce = build(eng, sigs, cfg)
        m_ce = monthly(r_ce["net"])
        eng.carry_daily = orig_carry * 0.5
        r_half = build(eng, sigs, cfg)
        m_half = monthly(r_half["net"])
        eng.carry_daily = orig_carry * 0
        r_zero = build(eng, sigs, cfg)
        m_zero = monthly(r_zero["net"])
        eng.carry_daily = orig_carry
        for label, rr, mm in [("逐日计提 (当前)", res, monthly(net)),
                              ("只在换月日兑现 (更接近实盘)", r_ce, m_ce),
                              ("carry 减半", r_half, m_half),
                              ("carry 置零 (纯 spot)", r_zero, m_zero)]:
            ann = (1 + mm).prod() ** (12 / len(mm)) - 1
            sh = evaluate(rr["net"], rr["gross"], rr["turnover"], "")["sharpe"]
            print(f"  {label:<32} 夏普 {sh:+7.3f} | 胜率 {(mm>0).mean():>6.2%} | 年化 {ann:+.2%}")
            out.setdefault("carry口径", []).append(
                {"口径": label, "夏普": sh, "胜率": float((mm > 0).mean()), "年化": float(ann)})

    # ══ 检验 4: 月胜率的结构 ══
    print(f"\n{'='*80}\n检验 4: 月胜率的结构 (是不是'每月小赚')\n{'='*80}",
          flush=True)
    pos = m[m > 0]; neg = m[m <= 0]
    print(f"  盈利月 {len(pos)} 个: 均值 {pos.mean():+.3%}, 合计 {pos.sum():+.2%}")
    print(f"  亏损月 {len(neg)} 个: 均值 {neg.mean():+.3%}, 合计 {neg.sum():+.2%}")
    print(f"  连续盈利月最长: {_max_streak(m > 0)}")
    print(f"  连续亏损月最长: {_max_streak(m <= 0)}")
    # 去掉最好的 5 个月后还剩多少胜率
    m2 = m.sort_values(ascending=False).iloc[5:]
    print(f"  去掉最好 5 个月后: 胜率 {(m2>0).mean():.2%}, 合计 {m2.sum():+.2%}")
    out["月胜率结构"] = {
        "盈利月数": int(len(pos)), "盈利月均值": float(pos.mean()),
        "亏损月数": int(len(neg)), "亏损月均值": float(neg.mean()),
        "去掉最好5个月后胜率": float((m2 > 0).mean()),
        "去掉最好5个月后合计": float(m2.sum()),
    }

    (FUT / "lookahead_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存 {FUT / 'lookahead_audit.json'}  ({time.time()-t0:.0f}s)")
    return 0


def _max_streak(mask: pd.Series) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""期货策略稳健性检验: 按项目 VALIDATION_GUIDE.md 的口径做全套验证.

检验项:
  A. 超额口径全套 (相对等权买入持有基准)
     策略 NW-t / 超额 NW-t / 超额月度胜率 / IR / 超额年化.
     指南明确: 判断策略有效性必须看超额的 NW-t, 不能只看策略本身的 t 值.
  B. 随机信号对照 (指南要求的必做项)
     保留真实信号的时间序列与截面分布, 只随机打乱"品种标签", 破坏它与收益
     的对应关系. 跑 N 次得到随机策略的夏普分布, 看真实策略处在什么分位.
     若真实策略夏普落在随机分布的 95% 分位以内, 说明 alpha 可能来自噪声.
  C. 成本敏感性: 0 / 1 / 3 / 5 / 10 / 20 bp 单边
  D. 参数扰动: 各参数 ±30%, 表现应平滑下降而非断崖
  E. 调仓频率敏感性: 降频后表现应平滑下降
  F. 滚动 12 月夏普分布

用法:
    python 脚本/期货/futures_robustness.py
    python 脚本/期货/futures_robustness.py --n-random 200
"""

from pathlib import Path
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantlab.futures.futures_backtest import Portfolio, evaluate, nw_t, parse_budget  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
OUT_DIR = os.path.join(PROJECT, "reports", "futures")
TRADING_DAYS = 252


def log(msg: str) -> None:
    print(msg, flush=True)


def monthly(net: pd.Series) -> pd.Series:
    return net.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()


def rolling_sharpe(net: pd.Series, window: int = 252) -> pd.Series:
    r = net.dropna()
    return (r.rolling(window).mean() / r.rolling(window).std(ddof=1)
            * np.sqrt(TRADING_DAYS)).dropna()


def build(eng, sigs, cfg):
    pf = Portfolio(
        eng, target_vol=cfg["target_vol"], vol_window=cfg["vol_window"],
        rebalance=cfg["rebalance"], hysteresis=cfg["hysteresis"],
        smooth_halflife=cfg["smooth_halflife"],
        family_budget=cfg["budget"], long_only=cfg.get("long_only", False),
        cost_bps=cfg["cost_bps"],
    )
    return pf.run(sigs)


def benchmark(eng) -> pd.Series:
    """基准: 品种池等权买入持有(不做杠杆, 不调仓)."""
    ret = eng.ret.reindex(eng.close.index).fillna(0.0)
    return ret.mean(axis=1)


def section_a(eng, sigs, cfg, res):
    """A. 超额口径全套."""
    log("")
    log("=" * 92)
    log("A. 超额口径检验 (基准 = 品种池等权买入持有)")
    log("=" * 92)
    net = res["net"]
    bm = benchmark(eng).reindex(net.index).fillna(0.0)
    exc = net - bm

    ann_r = (1.0 + net).prod() ** (TRADING_DAYS / len(net)) - 1.0
    ann_b = (1.0 + bm).prod() ** (TRADING_DAYS / len(bm)) - 1.0
    ann_e = (1.0 + exc).prod() ** (TRADING_DAYS / len(exc)) - 1.0
    vol_r = net.std(ddof=1) * np.sqrt(TRADING_DAYS)
    vol_b = bm.std(ddof=1) * np.sqrt(TRADING_DAYS)
    vol_e = exc.std(ddof=1) * np.sqrt(TRADING_DAYS)

    log(f"  策略年化   {ann_r:>8.2%}   波动 {vol_r:>7.2%}   夏普 {ann_r / vol_r:>6.2f}")
    log(f"  基准年化   {ann_b:>8.2%}   波动 {vol_b:>7.2%}   夏普 {ann_b / vol_b:>6.2f}")
    log(f"  超额年化   {ann_e:>8.2%}   波动 {vol_e:>7.2%}   "
        f"信息比率 IR {ann_e / vol_e:>6.2f}")

    t_strat = nw_t(net, lags=12)
    t_exc = nw_t(exc, lags=12)
    log("")
    log(f"  策略 NW-t   {t_strat:>7.3f}")
    log(f"  超额 NW-t   {t_exc:>7.3f}   <- 指南: 判断有效性必须看这个")
    log(f"  判定: {'alpha 显著(>2)' if abs(t_exc) > 2 else 'alpha 不显著'}")

    m_s = monthly(net)
    m_b = monthly(bm)
    m_e = (m_s - m_b)
    log("")
    log(f"  月度胜率       策略 {float((m_s > 0).mean()):.1%}   "
        f"超额 {float((m_e > 0).mean()):.1%}   "
        f"(指南参考: 超额月度胜率 68%~77%)")

    rs = rolling_sharpe(net)
    log("")
    log(f"  滚动 252 日夏普: 均值 {rs.mean():.2f}, 最低 {rs.min():.2f}, "
        f"为正比例 {float((rs > 0).mean()):.1%}")
    log(f"  (指南参考: 均值 1.48~1.62, 最低 -0.57~-0.16, 为正比例 95%~99%)")

    return {"策略NW-t": t_strat, "超额NW-t": t_exc, "IR": ann_e / vol_e,
            "超额年化": ann_e, "超额月度胜率": float((m_e > 0).mean())}


def section_b(eng, sigs, cfg, res, n_random, seed=20241124):
    """B. 随机信号对照."""
    log("")
    log("=" * 92)
    log(f"B. 随机信号对照 (n={n_random}, 打乱品种标签, 保留信号时间结构)")
    log("=" * 92)
    rng = np.random.default_rng(seed)
    real_sharpe = evaluate(res["net"], res["gross"], res["turnover"], "")["sharpe"]
    log(f"  真实策略夏普: {real_sharpe:.3f}")

    names = list(sigs.keys())
    sharpes = []
    for i in range(n_random):
        # 每个信号独立随机置换"品种列"的对应关系.
        # 关键: s.iloc[:, perm] 会把列标签一起带走, 必须再把列标签改回原顺序,
        # 这样数值被打乱而品种标签不变 —— 这才是"打乱品种标签"的本意.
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
        if (i + 1) % 20 == 0:
            log(f"    进度 {i + 1}/{n_random}")

    s = pd.Series(sharpes)
    if s.empty:
        log("  随机对照失败")
        return {}
    pct = float((s < real_sharpe).mean())
    log("")
    log(f"  随机策略夏普: 均值 {s.mean():.3f}, 标准差 {s.std(ddof=1):.3f}, "
        f"95% 分位 {s.quantile(0.95):.3f}, 最大 {s.max():.3f}")
    log(f"  真实策略夏普 {real_sharpe:.3f} 位于随机分布的 {pct:.1%} 分位")
    verdict = ("通过: 远超随机对照" if pct >= 0.95
               else "存疑: 未显著超过随机对照")
    log(f"  判定: {verdict}")
    return {"随机夏普均值": s.mean(), "随机夏普95分位": s.quantile(0.95),
            "真实夏普分位": pct}


def section_c(eng, sigs, cfg):
    """C. 成本敏感性."""
    log("")
    log("=" * 92)
    log("C. 成本敏感性 (单边, 一次往返算两倍)")
    log("=" * 92)
    rows = []
    for bp in [0.0, 1.0, 3.0, 5.0, 10.0, 20.0]:
        c2 = dict(cfg)
        c2["cost_bps"] = bp
        r = build(eng, sigs, c2)
        e = evaluate(r["net"], r["gross"], r["turnover"], "")
        rows.append({"成本bp": bp, "年化": e["ann_ret"], "夏普": e["sharpe"],
                     "MDD": e["mdd"], "年换手": e["ann_turnover"],
                     "年成本占比": e["ann_cost"], "月胜率": e["month_win"]})
    df = pd.DataFrame(rows).set_index("成本bp")
    log(df.to_string(float_format=lambda x: f"{x:>9.4f}"))
    return df


def section_d(eng, sigs, cfg):
    """D. 参数扰动 ±30%."""
    log("")
    log("=" * 92)
    log("D. 参数扰动 ±30% (表现应平滑下降而非断崖)")
    log("=" * 92)
    base = evaluate(*_triple(eng, sigs, cfg))
    base_sh = base["sharpe"]
    log(f"  基准配置夏普 {base_sh:.3f}")
    rows = [{"参数": "(基准)", "档位": "0%", "夏普": base_sh,
             "相对基准": 1.00, "年化": base["ann_ret"]}]

    specs = [
        ("目标波动", "target_vol", 0.08, 0.10, 0.12),
        ("滞回带", "hysteresis", 0.0035, 0.005, 0.0065),
        ("平滑hl", "smooth_halflife", 7.0, 10.0, 13.0),
        ("波动窗口", "vol_window", 42, 60, 78),
    ]
    for pname, key, lo, mid, hi in specs:
        for tag, val in [("-30%", lo), ("基准", mid), ("+30%", hi)]:
            c2 = dict(cfg)
            c2[key] = val
            r = build(eng, sigs, c2)
            e = evaluate(r["net"], r["gross"], r["turnover"], "")
            rows.append({"参数": pname, "档位": tag, "夏普": e["sharpe"],
                         "相对基准": e["sharpe"] / base_sh if base_sh else np.nan,
                         "年化": e["ann_ret"]})
    df = pd.DataFrame(rows)
    log(df.to_string(index=False, float_format=lambda x: f"{x:>9.4f}"))
    worst = df[df["相对基准"] < 0.5]
    log("")
    log(f"  相对基准跌破 50% 的档位数: {len(worst)} / {len(df) - 1}")
    log("  判定: " + ("平滑, 无断崖" if len(worst) == 0 else "存在断崖, 需排查"))
    return df


def _triple(eng, sigs, cfg):
    r = build(eng, sigs, cfg)
    return r["net"], r["gross"], r["turnover"]


def section_e(eng, sigs, cfg):
    """E. 调仓频率敏感性."""
    log("")
    log("=" * 92)
    log("E. 调仓频率敏感性 (降频后表现应平滑下降)")
    log("=" * 92)
    rows = []
    for reb, label in [("D", "日频"), ("W", "周频"), ("M", "月频")]:
        c2 = dict(cfg)
        c2["rebalance"] = reb
        r = build(eng, sigs, c2)
        e = evaluate(r["net"], r["gross"], r["turnover"], "")
        rows.append({"频率": label, "年化": e["ann_ret"], "夏普": e["sharpe"],
                     "MDD": e["mdd"], "月胜率": e["month_win"],
                     "年换手": e["ann_turnover"], "年成本": e["ann_cost"]})
    df = pd.DataFrame(rows).set_index("频率")
    log(df.to_string(float_format=lambda x: f"{x:>9.4f}"))
    return df


def main() -> int:
    p = argparse.ArgumentParser(description="期货策略稳健性检验")
    p.add_argument("--rebalance", default="D")
    p.add_argument("--target-vol", type=float, default=0.10)
    p.add_argument("--vol-window", type=int, default=60)
    p.add_argument("--hysteresis", type=float, default=0.005)
    p.add_argument("--smooth-halflife", type=float, default=10.0)
    p.add_argument("--cost-bps", type=float, default=3.0)
    p.add_argument("--budget", default="trend=0.5,basis=0.5,skew=0")
    p.add_argument("--n-random", type=int, default=100)
    p.add_argument("--out", default=OUT_DIR)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    eng = SignalEngine()
    sigs = eng.build_all()
    cfg = {
        "target_vol": args.target_vol, "vol_window": args.vol_window,
        "rebalance": args.rebalance, "hysteresis": args.hysteresis,
        "smooth_halflife": args.smooth_halflife,
        "budget": parse_budget(args.budget), "cost_bps": args.cost_bps,
    }
    log(f"配置: {cfg}")
    log(f"品种池 {len(eng.universe)} 个, 面板 {eng.close.shape[0]} 交易日")

    res = build(eng, sigs, cfg)

    summary = {}
    summary.update(section_a(eng, sigs, cfg, res))
    summary.update(section_b(eng, sigs, cfg, res, args.n_random))
    cost_df = section_c(eng, sigs, cfg)
    par_df = section_d(eng, sigs, cfg)
    freq_df = section_e(eng, sigs, cfg)

    cost_df.to_csv(os.path.join(args.out, "robustness_cost.csv"), encoding="utf-8-sig")
    par_df.to_csv(os.path.join(args.out, "robustness_params.csv"),
                  index=False, encoding="utf-8-sig")
    freq_df.to_csv(os.path.join(args.out, "robustness_freq.csv"), encoding="utf-8-sig")
    pd.DataFrame([summary]).to_csv(
        os.path.join(args.out, "robustness_summary.csv"), index=False, encoding="utf-8-sig")

    log("")
    log("=" * 92)
    log("稳健性检验汇总")
    log("=" * 92)
    for k, v in summary.items():
        log(f"  {k:<16} {v}")

    log("")
    log(f"输出 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

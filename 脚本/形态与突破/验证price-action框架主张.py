"""验证 price-action-analysis 的核心主张 —— "形态只有在脉络支持时才有交易意义"。

> 2026-12-10 ｜ 这是对该仓库的**实测检验**, 不是代码分析。

## 检验什么

该仓库框架的核心主张 (framework line 17/19/302):
    "阿布价格行为学的核心**不是识别孤立形态**"
    "形态只有在**脉络和动能**支持时才有交易意义"
    评价形态时"不先问这叫什么形态, 先问它出现在趋势/通道还是交易区间"

**可检验的假设**: 把形态信号按"脉络"(市场状态) 分组后,
    某些状态下的形态信号应该有显著正超额, 而孤立形态信号整体没有。

**若假设成立** → 该框架有实用价值, 值得接入
**若假设不成立** → 即使按它的方法论做状态条件化, 也没有 alpha

## 量化框架的 5 类状态

框架给的是散文判据, 必须转成可计算规则:

| 框架状态 | 框架原文判据 | 量化代理 |
|---|---|---|
| 强趋势 | 连续同向实体、回调浅、反向K缺跟进 | 效率比(ER)高 + 回调幅度浅 |
| 通道 | 沿斜率推进, 但重叠增加、回调更深 | ER 中等 + 回调深 |
| 交易区间 | 上下边界清楚, 重叠多, 突破常失败 | ER 低 + 价格围绕均线震荡 |
| 突破阶段 | 价格离开前结构 | 刚突破 N 日高低点 |
| 反转尝试 | 需趋势线突破、回测失败、二次进场 | 破趋势线后回测 |

**动能** (框架的另一维度): 实体/影线比、连续性。
    量化: 当根K线实体占比、突破后的跟进K数量。

## 检验设计

    形态信号: Donchian 突破 (不需要辨识几何形态, 识别率≈100%)
              —— 这样"识别率"不是变量, 只有"脉络"是变量
    基准:     等权全市场 (含退市) —— S19 的教训, 不能用市值加权指数
    对照:     随机选股 (同流程同换手)
    分组:     按状态 × 动能 分组, 看各组超额

## 输出

    reports/pattern_events/price_action_context_test.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244


# ---------------------------------------------------------------- 状态量化


def efficiency_ratio(px: pd.DataFrame, w: int = 20) -> pd.DataFrame:
    """效率比 ER = |净位移| / 路径长度。

    框架的"强趋势"= ER 高 (路径直), "交易区间"= ER 低 (来回震荡)。
    这是 Al Brooks "脉络" 的标准量化代理。
    """
    net = (px - px.shift(w)).abs()
    path = px.diff().abs().rolling(w, min_periods=w // 2).sum()
    return (net / path.replace(0, np.nan))


def pullback_depth(px: pd.DataFrame, w: int = 20) -> pd.DataFrame:
    """回调深度 = 从区间高点回撤的幅度。

    框架: "强趋势回调浅", "通道回调更深"。
    """
    hi = px.rolling(w, min_periods=w // 2).max()
    lo = px.rolling(w, min_periods=w // 2).min()
    rng = (hi - lo).replace(0, np.nan)
    return (hi - px) / rng          # 0 = 在高点, 1 = 在低点


def classify_state(px: pd.DataFrame) -> dict:
    """把框架的 5 类状态量化。

    用**当日及之前**的数据, 无未来函数。
    """
    er20 = efficiency_ratio(px, 20)
    er60 = efficiency_ratio(px, 60)
    pb = pullback_depth(px, 20)
    ma60 = px.rolling(60, min_periods=30).mean()
    dev = (px / ma60 - 1.0)          # 偏离均线的幅度

    # 突破阶段: 刚突破 20 日高/低
    hi20 = px.rolling(20, min_periods=10).max().shift(1)
    lo20 = px.rolling(20, min_periods=10).min().shift(1)
    just_broke_up = px > hi20
    just_broke_dn = px < lo20

    # ⚠️⚠️ 关键: 状态**不能**包含"突破阶段" ——
    #   我们的形态信号就是 Donchian 突破 (close > 20/55日高点),
    #   如果状态里也有"刚突破", 那状态条件化就是**同义反复** (第一版犯了这个错,
    #   结果只有"突破阶段"有信号, 其它状态 n=0, 根本没检验到框架的主张)。
    #   所以脉络必须用**与信号无关**的独立数据定义:
    #     - er60 (60日效率比): 路径直不直 → 强趋势 vs 震荡
    #     - pullback (20日回撤深度): 回调浅不浅
    #     - dev (偏离60日均线): 位置
    state = pd.DataFrame("", index=px.index, columns=px.columns)
    state = state.mask((er60 > 0.45) & (pb < 0.35), "强趋势")
    state = state.mask((state == "") & (er60 > 0.30) & (er60 <= 0.45), "通道")
    state = state.mask((state == "") & (er60 <= 0.30) & (dev.abs() < 0.06),
                       "交易区间")
    state = state.mask(state == "", "反转尝试")
    return {"state": state, "er20": er20, "er60": er60,
            "pullback": pb, "dev_from_ma": dev}


def momentum(ohlc: dict, px: pd.DataFrame) -> pd.DataFrame:
    """动能: 实体占整根K线的比例 (框架: "实体、影线、幅度")。"""
    body = (ohlc["close"] - ohlc["open"]).abs()
    rng = (ohlc["high"] - ohlc["low"]).replace(0, np.nan)
    return body / rng


# ---------------------------------------------------------------- 检验


def main() -> int:
    print("加载数据 ...", flush=True)
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp("2016-01-01")]
    n = len(px)
    print(f"  {n} 个交易日, {px.shape[1]} 只股票")

    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    ret = px.pct_change().fillna(0.0)

    # ── 等权全市场基准 (含退市) —— S19 的教训 ──
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    v = valid.to_numpy()
    r_arr = ret.to_numpy()
    cnt = (v & np.isfinite(r_arr)).sum(axis=1)
    sums = np.where(v & np.isfinite(r_arr), r_arr, 0.0).sum(axis=1)
    ew = np.zeros(n)
    ew[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)
    bm_cagr = np.prod(1 + ew) ** (TRADING_DAYS / n) - 1
    print(f"  等权全市场(含退市) 年化 {bm_cagr:+.2%}")

    # ── 状态分类 ──
    print("\n量化框架的 5 类状态 ...", flush=True)
    st = classify_state(px)
    state = st["state"]
    print("  状态分布 (按 股票×日 计数):")
    vals, cnts = np.unique(state.to_numpy()[state.to_numpy() != ""],
                           return_counts=True)
    tot = cnts.sum()
    for vv, cc in sorted(zip(vals, cnts), key=lambda x: -x[1]):
        print(f"    {vv:<8} {cc:>9}  ({cc/tot:.1%})")

    # ── 形态信号: Donchian 突破 (识别率≈100%, 不需辨识几何形态) ──
    print("\n构造 Donchian 突破信号 ...", flush=True)
    hi55 = px.rolling(55, min_periods=28).max().shift(1)
    lo20 = px.rolling(20, min_periods=10).min().shift(1)
    sig_long = (px > hi55) & valid
    sig_short = (px < lo20) & valid
    print(f"  做多信号 {int(sig_long.to_numpy().sum())} 个, "
          f"做空信号 {int(sig_short.to_numpy().sum())} 个")

    # ── 前瞻收益 (10 日, T+1 开盘买入) ──
    fwd = (px.shift(-11) / px.shift(-1) - 1.0)

    # ── 核心检验: 按状态分组的超额 ──
    print("\n" + "=" * 96)
    print("★ 核心检验: 形态信号按【脉络状态】分组后的 10 日超额")
    print("  (基准 = 等权全市场含退市; 若框架主张成立, 某些状态应有显著正超额)")
    print("=" * 96)
    print(f"{'状态':<10} {'方向':<5} {'n':>8} {'原始':>9} {'超额':>9} "
          f"{'t':>7} {'逐年为正':>9}")

    results = []
    for sname in ["强趋势", "通道", "交易区间", "反转尝试"]:
        m_state = (state == sname).to_numpy()
        for dname, sig in (("多", sig_long), ("空", sig_short)):
            m = sig.to_numpy() & m_state
            n_sig = int(m.sum())
            if n_sig < 200:
                continue
            f_all = fwd.to_numpy()[m]
            bench_fwd = pd.Series(ew).rolling(10).sum().shift(-10).to_numpy()
            bf_all = np.broadcast_to(bench_fwd[:, None], fwd.shape)[m]
            # ⚠️ f 与 bf 必须用**同一个**有限掩码, 否则长度对不上
            ok = np.isfinite(f_all) & np.isfinite(bf_all)
            f = f_all[ok]
            bf = bf_all[ok]
            if len(f) < 200:
                continue
            raw = float(np.mean(f))
            ex = f - bf
            if len(ex) < 100:
                continue
            t = float(ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex)))) \
                if ex.std(ddof=1) > 0 else float("nan")
            # 逐年
            dates_sig = np.broadcast_to(
                px.index.to_numpy()[:, None], fwd.shape)[m][ok]
            yrs = pd.DatetimeIndex(dates_sig).year.to_numpy()
            byy = {}
            for y in np.unique(yrs):
                mk = yrs == y
                if mk.sum() >= 30:
                    byy[int(y)] = float(ex[mk].mean())
            pos = sum(1 for v_ in byy.values() if v_ > 0)
            results.append({"state": sname, "direction": dname,
                            "n": int(len(ex)), "raw": raw,
                            "excess": float(ex.mean()), "t": t,
                            "by_year": byy,
                            "years_positive": f"{pos}/{len(byy)}"})
            print(f"{sname:<10} {dname:<5} {len(ex):>8} {raw:>8.2%} "
                  f"{ex.mean():>8.2%} {t:>+7.2f} {pos}/{len(byy):>6}")

    # ── 孤立形态 (不分状态) 的整体表现 ──
    print("\n" + "=" * 96)
    print("★ 对照: 孤立形态信号 (不分状态) 的整体超额")
    print("=" * 96)
    for dname, sig in (("做多", sig_long), ("做空", sig_short)):
        m = sig.to_numpy()
        f_all = fwd.to_numpy()[m]
        bench_fwd = pd.Series(ew).rolling(10).sum().shift(-10).to_numpy()
        bf_all = np.broadcast_to(bench_fwd[:, None], fwd.shape)[m]
        ok = np.isfinite(f_all) & np.isfinite(bf_all)
        f = f_all[ok]
        bf = bf_all[ok]
        ex = f - bf
        t = float(ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex)))) \
            if ex.std(ddof=1) > 0 else float("nan")
        print(f"  {dname}突破: n={len(ex)}  原始 {f.mean():+.2%}  "
              f"超额 {ex.mean():+.2%}  t={t:+.2f}")

    # ── 最好的状态组 vs 随机对照 ──
    if results:
        best = max(results, key=lambda r: r["excess"])
        print("\n" + "=" * 96)
        print(f"★ 最优状态组: {best['state']} {best['direction']}  "
              f"超额 {best['excess']:+.2%}  t={best['t']:+.2f}")
        print("=" * 96)
        print("  逐年超额: " + " ".join(
            f"{y}:{v_:+.1%}" for y, v_ in sorted(best["by_year"].items())))

        # 随机对照: 同状态同数量, 随机选股
        rng = np.random.default_rng(20241210)
        m_state = (state == best["state"]).to_numpy()
        pool = valid.to_numpy() & m_state
        n_target = best["n"]
        sims = []
        for _ in range(200):
            # 随机挑同样数量的 (日期, 股票) 样本
            idxs = np.argwhere(pool)
            if len(idxs) < n_target:
                break
            sel = idxs[rng.choice(len(idxs), size=min(n_target, len(idxs)),
                                 replace=False)]
            f_all = fwd.to_numpy()[sel[:, 0], sel[:, 1]]
            bench_fwd = pd.Series(ew).rolling(10).sum().shift(-10).to_numpy()
            bf_all = bench_fwd[sel[:, 0]]
            ok = np.isfinite(f_all) & np.isfinite(bf_all)
            if ok.sum() < 100:
                continue
            sims.append(float((f_all[ok] - bf_all[ok]).mean()))
        if sims:
            sims = np.array(sims)
            pct = float((sims < best["excess"]).mean())
            print(f"\n  随机对照 ({len(sims)} 次, 同状态同数量): "
                  f"均值 {sims.mean():+.2%}  P95 {np.percentile(sims,95):+.2%}")
            print(f"  真实 {best['excess']:+.2%} → {pct:.0%} 分位  "
                  f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    out = {"benchmark_等权全市场": float(bm_cagr),
           "state_distribution": {str(v_): int(c_) for v_, c_ in
                                  zip(vals, cnts)},
           "by_state": results,
           "note": "检验框架核心主张: 形态信号按脉络状态分组后是否有显著正超额"}
    (ROOT / "reports/pattern_events/price_action_context_test.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/price_action_context_test.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

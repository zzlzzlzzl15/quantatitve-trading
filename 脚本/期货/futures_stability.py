#!/usr/bin/env python3
"""月度稳定性诊断: 回答"能不能做出月度收益非常稳定的期货组合"这个问题.

稳定性不是靠看年化收益判断的, 而是靠五个硬指标:
  S1 月胜率        正收益月份占比. 稳定组合通常 55%~70%, 暴利组合可能只有 45%.
  S2 最差单月      单月最大亏损. 稳定组合通常不超过 -4%~-6%.
  S3 最差滚动12月  任意时点进场后未来一年的最差年化. 这是"最难受的持有体验",
                    也是机构客户最关心的指标(超过 0 才敢长期持有).
  S4 最长连亏月    连续亏损月数. 稳定组合一般不超过 3 个月.
  S5 月度收益质量  月度收益的"信噪比" = |月度均值| / 月度标准差.

本脚本做三件事:
  1. 参数网格扫描, 找出"稳定性高原"(而不是单点最优)
  2. 滚动窗口分析, 定位历史上最难受的 12 个月窗口
  3. 三族收益归因, 看月度收益由谁贡献、波动由谁贡献

用法:
    python 脚本/期货/futures_stability.py
    python 脚本/期货/futures_stability.py --grid          # 跑参数网格(较慢)
"""

from pathlib import Path
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantlab.futures.futures_backtest import Portfolio, evaluate, fmt_table, nw_t, parse_budget  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
OUT_DIR = os.path.join(PROJECT, "reports", "futures")
TRADING_DAYS = 252


def log(msg: str) -> None:
    print(msg, flush=True)


def monthly_returns(net: pd.Series) -> pd.Series:
    return net.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()


def worst_rolling_12m(m: pd.Series) -> tuple[float, str]:
    """滚动 12 个月年化收益的最小值, 以及对应窗口的起止月份."""
    if len(m) < 12:
        return float("nan"), ""
    ann = (1.0 + m).rolling(12).apply(np.prod, raw=False).pow(12.0 / 12.0) - 1.0
    ann = ann.dropna()
    if ann.empty:
        return float("nan"), ""
    idx = ann.idxmin()
    start = idx - pd.DateOffset(months=11)
    return float(ann.min()), f"{start.strftime('%Y-%m')} ~ {idx.strftime('%Y-%m')}"


def longest_loss_streak(m: pd.Series) -> int:
    neg = (m < 0).astype(int)
    run = best = 0
    for v in neg:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def stability_profile(net: pd.Series, label: str = "") -> dict:
    """把 evaluate 的结果补齐为稳定性画像."""
    r = net.dropna()
    m = monthly_returns(r)
    if len(m) < 12:
        return {"label": label}
    w12, w12_win = worst_rolling_12m(m)
    streak = longest_loss_streak(m)
    m_std = m.std(ddof=1)
    quality = abs(m.mean()) / m_std if m_std > 0 else np.nan
    return {
        "label": label,
        "月胜率": (m > 0).mean(),
        "最差单月": m.min(),
        "最好单月": m.max(),
        "月度std": m_std,
        "月度均值": m.mean(),
        "月度信噪比": quality,
        "最长连亏月": streak,
        "最差滚动12月": w12,
        "最差12月窗口": w12_win,
        "偏度": m.skew(),
        "月NW-t": nw_t(m, lags=6),
    }


def print_stability(prof: dict) -> None:
    log("")
    log("=" * 96)
    log(f"月度稳定性画像: {prof.get('label', '')}")
    log("=" * 96)
    # 显式指定显示格式, 不能靠 key 里含"月"来猜 —— "最长连亏月"是个数不是百分比
    pct_keys = {"月胜率", "最差单月", "最好单月", "月度均值", "月度std", "最差滚动12月"}
    for k in ["月胜率", "最差单月", "最好单月", "月度均值", "月度std", "月度信噪比",
              "最长连亏月", "最差滚动12月", "偏度", "月NW-t"]:
        v = prof.get(k)
        if v is None:
            continue
        if isinstance(v, str):
            log(f"  {k:<14} {v}")
        elif k in pct_keys:
            log(f"  {k:<14} {v:>10.2%}")
        elif k == "最长连亏月":
            log(f"  {k:<14} {int(v):>10d} 个月")
        else:
            log(f"  {k:<14} {v:>10.3f}")
    if prof.get("最差12月窗口"):
        log(f"  最难持有区间    {prof['最差12月窗口']}")


def run_grid(eng: SignalEngine, sigs: dict, args) -> pd.DataFrame:
    """参数网格扫描: 找稳定性高原而不是单点最优."""
    log("")
    log("=" * 110)
    log("参数网格扫描 (找稳定性高原)")
    log("=" * 110)
    rows = []
    grid = itertools.product(
        [args.rebalance],                     # 频率单独扫
        [0.06, 0.08, 0.10, 0.12, 0.15],       # 目标波动
        [0.0, 0.003, 0.005, 0.01],            # 滞回带
    )
    for reb, tv, hyst in grid:
        pf = Portfolio(eng, target_vol=tv, vol_window=args.vol_window,
                       rebalance=reb, hysteresis=hyst,
                       smooth_halflife=args.smooth_halflife,
                       cost_bps=args.cost_bps)
        try:
            r = pf.run(sigs)
        except SystemExit:
            continue
        e = evaluate(r["net"], r["gross"], r["turnover"], f"{reb}/{tv:.0%}/{hyst:.1%}")
        p = stability_profile(r["net"], f"{reb}/{tv:.0%}/{hyst:.1%}")
        rows.append({
            "调仓": reb, "目标波动": tv, "滞回带": hyst,
            "年化": e.get("ann_ret"), "夏普": e.get("sharpe"),
            "月胜率": p.get("月胜率"), "最差单月": p.get("最差单月"),
            "月度std": p.get("月度std"), "连亏月": p.get("最长连亏月"),
            "最差滚动12月": p.get("最差滚动12月"),
            "年换手": e.get("ann_turnover"), "年成本": e.get("ann_cost"),
        })
        log(f"  {reb}/{tv:.0%}/{hyst:.1%}  年化 {e.get('ann_ret', float('nan')):>7.2%} "
            f"夏普 {e.get('sharpe', float('nan')):>6.2f} "
            f"月胜率 {p.get('月胜率', float('nan')):>6.1%} "
            f"最差月 {p.get('最差单月', float('nan')):>7.2%} "
            f"最差12月 {p.get('最差滚动12月', float('nan')):>8.2%}")
    return pd.DataFrame(rows)


def attribution(eng: SignalEngine, sigs: dict, args) -> None:
    """三族收益归因: 谁贡献收益, 谁贡献波动."""
    log("")
    log("=" * 96)
    log("三族收益归因 (各族单独跑, 分解收益与波动)")
    log("=" * 96)
    from quantlab.futures.futures_backtest import FAMILY_MEMBERS

    rows = []
    contrib = {}
    for fam, members in FAMILY_MEMBERS.items():
        sub = {m: sigs[m] for m in members if m in sigs}
        pf = Portfolio(eng, target_vol=args.target_vol, vol_window=args.vol_window,
                       rebalance=args.rebalance, hysteresis=args.hysteresis,
                       smooth_halflife=args.smooth_halflife,
                       family_budget={fam: 1.0}, cost_bps=args.cost_bps)
        try:
            r = pf.run(sub)
        except SystemExit:
            continue
        w = r["held_weights"]
        ret = eng.ret.reindex(w.index).fillna(0.0)
        contrib[fam] = (w * ret).sum(axis=1)
        e = evaluate(r["net"], r["gross"], r["turnover"], fam)
        p = stability_profile(r["net"], fam)
        rows.append({
            "族": fam, "年化": e.get("ann_ret"), "波动": e.get("ann_vol"),
            "夏普": e.get("sharpe"), "月胜率": p.get("月胜率"),
            "最差单月": p.get("最差单月"), "连亏月": p.get("最长连亏月"),
            "年换手": e.get("ann_turnover"),
        })
    if rows:
        df = pd.DataFrame(rows).set_index("族")
        log(df.to_string(float_format=lambda x: f"{x:>10.4f}"))

    if len(contrib) > 1:
        cr = pd.DataFrame(contrib).corr()
        log("")
        log("族间日收益相关性:")
        log(cr.to_string(float_format=lambda x: f"{x:>8.3f}"))

        # 组合的月度收益里, 各族的贡献
        log("")
        log("族间月度收益相关性(决定组合能否平滑):")
        cm = pd.DataFrame(contrib).resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
        log(cm.corr().to_string(float_format=lambda x: f"{x:>8.3f}"))


def main() -> int:
    p = argparse.ArgumentParser(description="期货组合月度稳定性诊断")
    p.add_argument("--rebalance", default="M")
    p.add_argument("--target-vol", type=float, default=0.10)
    p.add_argument("--vol-window", type=int, default=60)
    p.add_argument("--hysteresis", type=float, default=0.005)
    p.add_argument("--smooth-halflife", type=float, default=10.0)
    p.add_argument("--cost-bps", type=float, default=3.0)
    p.add_argument("--grid", action="store_true", help="跑参数网格扫描")
    p.add_argument("--budget", default="",
                   help="族预算, 如 trend=0.5,basis=0.5,skew=0")
    p.add_argument("--universe", default="all",
                   help="品种池: all 或逗号分隔的品种代码")
    p.add_argument("--start", default="", help="回测起始日 YYYYMMDD")
    p.add_argument("--end", default="", help="回测结束日 YYYYMMDD")
    p.add_argument("--out", default=OUT_DIR)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    uni = None
    if args.universe and args.universe.lower() != "all":
        uni = [x.strip().upper() for x in args.universe.split(",") if x.strip()]

    eng = SignalEngine(universe_filter=uni)
    budget = parse_budget(args.budget) if args.budget else None
    if budget:
        log(f"族预算: {budget}")
    if args.start:
        eng.close = eng.close.loc[eng.close.index >= pd.Timestamp(args.start)]
    if args.end:
        eng.close = eng.close.loc[eng.close.index <= pd.Timestamp(args.end)]
    eng.ret = np.log(eng.close).diff()
    eng.volume = eng.volume.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.roll_yield = eng.roll_yield.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.term_slope = eng.term_slope.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.basis_rate = eng.basis_rate.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.carry_daily = eng.carry_daily.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.carry_event = eng.carry_event.reindex(index=eng.close.index, columns=eng.close.columns)

    sigs = eng.build_all()
    log(f"品种池 {len(eng.universe)} 个, 信号 {len(sigs)} 个, "
        f"面板 {eng.close.shape[0]} 交易日")

    pf = Portfolio(eng, target_vol=args.target_vol, vol_window=args.vol_window,
                   rebalance=args.rebalance, hysteresis=args.hysteresis,
                   smooth_halflife=args.smooth_halflife,
                   family_budget=budget, cost_bps=args.cost_bps)
    res = pf.run(sigs)

    prof = stability_profile(res["net"], "核心组合")
    print_stability(prof)

    # 月度收益序列
    m = monthly_returns(res["net"])
    log("")
    log(f"月度收益分布({len(m)} 个月):")
    q = m.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    log("  " + "  ".join(f"{k:.0%}={v:+.2%}" for k, v in q.items()))
    log(f"  均值 {m.mean():+.3%}/月, 标准差 {m.std(ddof=1):.3%}, "
        f"偏度 {m.skew():+.2f}, 峰度 {m.kurtosis():+.2f}")
    log(f"  最差 5 个月: {', '.join(f'{x:.0%}' for x in m.nsmallest(5))}")
    log(f"  最好 5 个月: {', '.join(f'{x:.0%}' for x in m.nlargest(5))}")

    # 最差的滚动 12 月
    w12, win = worst_rolling_12m(m)
    log("")
    log(f"滚动 12 月年化收益: 最小 {w12:.2%} ({win}), "
        f"中位数 {((1+m).rolling(12).apply(np.prod).pow(1)-1).median():.2%}")

    # 滚动 24 月 / 36 月
    for w in (24, 36):
        if len(m) >= w:
            a = (1.0 + m).rolling(w).apply(np.prod).pow(12.0 / w) - 1.0
            log(f"滚动 {w} 月年化: 最小 {a.min():.2%}, 中位数 {a.median():.2%}, "
                f"最大 {a.max():.2%}")

    # 归因
    attribution(eng, sigs, args)

    # 参数网格
    if args.grid:
        gdf = run_grid(eng, sigs, args)
        if not gdf.empty:
            gdf.to_csv(os.path.join(args.out, "stability_grid.csv"),
                       index=False, encoding="utf-8-sig")
            log("")
            log("按'最差滚动12月'排序(越靠前越稳):")
            log(gdf.sort_values("最差滚动12月", ascending=False).to_string(
                index=False, float_format=lambda x: f"{x:.4f}"))

    # 保存
    m.to_frame("月收益").to_csv(
        os.path.join(args.out, "stability_monthly.csv"), encoding="utf-8-sig")
    log("")
    log(f"输出 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

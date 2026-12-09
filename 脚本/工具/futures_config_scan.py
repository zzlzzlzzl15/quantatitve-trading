#!/usr/bin/env python3
"""策略配置扫描: 找"稳健的配置高原", 而不是"样本内最优的单点".

为什么必须做样本内/样本外分离:
  本项目已有 16 年日线数据, 若在同一段数据上比较几十个配置, 很容易挑到
  纯噪声的最优点. 本脚本把样本切成两段:
    IS(样本内) 2010-01-01 ~ 2018-12-31  —— 只有沪市 16 个品种有合约级数据
    OOS(样本外) 2019-01-01 ~ 至今     —— 完整品种池(67 个)
  只有当一个配置在两段都排在前列, 且邻居配置也不错(高原而非尖峰), 才是可用的.

扫描维度刻意控制在 4 个以内, 避免多重比较把噪声当真信号.

用法:
    python 脚本/期货/futures_config_scan.py
"""

from pathlib import Path
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantlab.futures.futures_backtest import Portfolio, evaluate  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
OUT_DIR = os.path.join(PROJECT, "reports", "futures")

IS_START, IS_END = "20100101", "20181231"
OOS_START = "20190101"


def log(msg: str) -> None:
    print(msg, flush=True)


def monthly(net: pd.Series) -> pd.Series:
    return net.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()


def streak(m: pd.Series) -> int:
    neg = (m < 0).astype(int)
    run = best = 0
    for v in neg:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def run_one(eng: SignalEngine, sigs: dict, cfg: dict) -> dict:
    pf = Portfolio(
        eng, target_vol=cfg["target_vol"], vol_window=cfg["vol_window"],
        rebalance=cfg["rebalance"], hysteresis=cfg["hysteresis"],
        smooth_halflife=cfg["smooth_halflife"],
        family_budget=cfg["budget"], long_only=cfg["long_only"],
        cost_bps=cfg["cost_bps"],
    )
    try:
        r = pf.run(sigs)
    except SystemExit:
        return {}
    e = evaluate(r["net"], r["gross"], r["turnover"], "")
    m = monthly(r["net"])
    if len(m) < 12:
        return {}
    # 滚动 12 月年化的最小值
    a12 = (1.0 + m).rolling(12).apply(np.prod, raw=False) - 1.0
    a12 = a12.dropna()
    return {
        "年化": e.get("ann_ret"),
        "夏普": e.get("sharpe"),
        "MDD": e.get("mdd"),
        "月胜率": (m > 0).mean(),
        "最差月": m.min(),
        "月度std": m.std(ddof=1),
        "连亏月": streak(m),
        "最差滚动12月": float(a12.min()) if len(a12) else np.nan,
        "年换手": e.get("ann_turnover"),
    }


def slice_eng(eng: SignalEngine, start: str | None, end: str | None) -> SignalEngine:
    """按区间切片引擎(浅拷贝, 不改动原对象的关键属性)."""
    import copy
    e2 = copy.copy(eng)
    e2.close = eng.close
    if start:
        e2.close = e2.close.loc[e2.close.index >= pd.Timestamp(start)]
    if end:
        e2.close = e2.close.loc[e2.close.index <= pd.Timestamp(end)]
    e2.ret = np.log(e2.close).diff()
    cols = e2.close.columns
    idx = e2.close.index
    for attr in ["volume", "roll_yield", "term_slope", "basis_rate",
                 "carry_daily", "carry_event"]:
        setattr(e2, attr, getattr(eng, attr).reindex(index=idx, columns=cols))
    return e2


def main() -> int:
    p = argparse.ArgumentParser(description="期货策略配置扫描(IS/OOS 分离)")
    p.add_argument("--cost-bps", type=float, default=3.0)
    p.add_argument("--vol-window", type=int, default=60)
    p.add_argument("--smooth-halflife", type=float, default=10.0)
    p.add_argument("--hysteresis", type=float, default=0.005)
    p.add_argument("--out", default=OUT_DIR)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    eng = SignalEngine()
    sigs_all = eng.build_all()
    log(f"品种池 {len(eng.universe)} 个, 面板 {eng.close.shape[0]} 个交易日, "
        f"{eng.close.index.min().date()} ~ {eng.close.index.max().date()}")

    eng_is = slice_eng(eng, None, IS_END)
    eng_oos = slice_eng(eng, OOS_START, None)

    # 预算方案: 检验偏度族是否该退出
    budgets = {
        "无偏度(趋势+基差)": {"trend": 0.60, "basis": 0.40, "skew": 0.0},
        "偏度10%": {"trend": 0.55, "basis": 0.35, "skew": 0.10},
        "偏度20%(默认)": {"trend": 0.50, "basis": 0.30, "skew": 0.20},
        "偏度30%": {"trend": 0.45, "basis": 0.25, "skew": 0.30},
        "趋势50基差50": {"trend": 0.50, "basis": 0.50, "skew": 0.0},
        "趋势70基差30": {"trend": 0.70, "basis": 0.30, "skew": 0.0},
    }

    rows = []
    # 注意: itertools.product 返回的是迭代器, 用 len(list(grid)) 统计会耗尽它,
    # 导致后续循环为空. 必须先物化成 list.
    grid = list(itertools.product(
        list(budgets.keys()),
        ["D", "W", "M"],
        [0.08, 0.10, 0.12],
        [False, True],          # 多空 / 只做多
    ))
    total = len(grid)
    log(f"扫描 {total} 个配置 x 2 个区间(IS/OOS) ...")

    for i, (bname, reb, tv, lo) in enumerate(grid, 1):
        cfg = {
            "budget": budgets[bname], "rebalance": reb, "target_vol": tv,
            "vol_window": args.vol_window, "hysteresis": args.hysteresis,
            "smooth_halflife": args.smooth_halflife, "long_only": lo,
            "cost_bps": args.cost_bps,
        }
        is_r = run_one(eng_is, sigs_all, cfg)
        oos_r = run_one(eng_oos, sigs_all, cfg)
        if not is_r or not oos_r:
            continue
        rows.append({
            "预算": bname, "频率": reb, "目标波动": tv,
            "只做多": "Y" if lo else "N",
            **{f"IS_{k}": v for k, v in is_r.items()},
            **{f"OOS_{k}": v for k, v in oos_r.items()},
        })
        if i % 10 == 0:
            log(f"  进度 {i}/{total}")

    df = pd.DataFrame(rows)
    if df.empty:
        log("无有效配置")
        return 1

    df["配置"] = (df["预算"] + "|" + df["频率"] + "|"
                 + df["目标波动"].map("{:.0%}".format) + "|"
                 + df["只做多"].map({"Y": "多", "N": "空"}))
    df.to_csv(os.path.join(args.out, "config_scan.csv"),
              index=False, encoding="utf-8-sig")

    # ---- 展示: 按 OOS 月胜率 与 OOS 夏普 排序 ----
    show = df[["配置", "IS_年化", "IS_夏普", "IS_月胜率", "IS_最差月",
               "OOS_年化", "OOS_夏普", "OOS_月胜率", "OOS_最差月",
               "OOS_连亏月", "OOS_最差滚动12月", "OOS_年换手"]]

    log("")
    log("=" * 150)
    log("按 OOS 夏普排序")
    log("=" * 150)
    log(show.sort_values("OOS_夏普", ascending=False).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))

    log("")
    log("=" * 150)
    log("按 OOS 月胜率排序 (稳定性优先)")
    log("=" * 150)
    log(show.sort_values("OOS_月胜率", ascending=False).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- IS/OOS 一致性: 排名相关 ----
    log("")
    log("=" * 90)
    log("IS 与 OOS 的排名一致性(越高越好)")
    log("=" * 90)
    for metric in ["年化", "夏普", "月胜率"]:
        a = df[f"IS_{metric}"].rank(ascending=False)
        b = df[f"OOS_{metric}"].rank(ascending=False)
        c = a.corr(b)
        log(f"  {metric:<8} Spearman 排名相关 = {c:+.3f}")

    # ---- 稳定性高原: 同一预算/频率下, 目标波动的小幅扰动是否稳健 ----
    log("")
    log("=" * 90)
    log("稳定性高原检查: 同一(预算,频率)下目标波动 8%/10%/12% 的表现区间")
    log("=" * 90)
    g = df.groupby(["预算", "频率"])["OOS_夏普"]
    plat = g.agg(["min", "max", "mean", "std"]).reset_index()
    plat["高原宽度"] = plat["max"] - plat["min"]
    log(plat.sort_values("mean", ascending=False).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))

    log("")
    log(f"输出 -> {args.out}/config_scan.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""状态机择时价值的第二层验证 (指数层面 + 稳健性)。

问题: 用"等权全市场个股"验证, 差异被个股噪音淹没 (标准差 11-14% vs 均值差 1%)。
本脚本改为:
  1. **指数层面**: 三个指数在各状态下的未来收益 (信噪比高得多);
  2. **时间稳健性**: 逐样本外(样本内/外)拆分, 看 edge 是否只来自个别年份;
  3. **状态持续性**: 各状态的典型持续天数 (择时成本与可执行性);
  4. **风格判定有效性**: 当风格=创业板时, 创业板相对上证是否真的更强。
"""
from __future__ import annotations
import sys

import argparse
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
IDX_DIR = ROOT / "data" / "akshare_cn_1d"
REGIME = ROOT / "reports" / "market_regime" / "regime_daily.csv"

INDEXES = {"SH000001": "上证", "SZ399001": "深证", "SZ399006": "创业板"}
HOLD = 10


def load_index(code: str) -> pl.DataFrame:
    df = pl.read_csv(IDX_DIR / f"{code}.csv", columns=["date", "open", "close"])
    df = df.with_columns(pl.col("date").str.to_date())
    # T+1 开盘买入, 持有 HOLD 日
    df = df.with_columns([
        pl.col("open").shift(-1).alias("next_open"),
        pl.col("close").shift(-(HOLD + 1)).alias("exit_close"),
    ])
    df = df.filter(pl.col("next_open").is_not_null() & pl.col("exit_close").is_not_null())
    return df.with_columns(
        (pl.col("exit_close") / pl.col("next_open") - 1).alias("fwd_ret")
    ).select(["date", "fwd_ret"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", type=int, default=HOLD)
    args = ap.parse_args()

    reg = pl.read_csv(REGIME, try_parse_dates=True).select(
        ["date", "state", "pos_cap", "style"]).with_columns(pl.col("date").cast(pl.Date))

    print("=== 指数层面: 各状态下的未来收益 ===")
    tables = []
    for code, label in INDEXES.items():
        df = load_index(code).join(reg, on="date", how="inner")
        g = df.group_by("state").agg([
            pl.len().alias("n"),
            pl.col("fwd_ret").mean().alias("mean"),
            pl.col("fwd_ret").median().alias("median"),
            (pl.col("fwd_ret") > 0).mean().alias("win"),
        ]).with_columns(pl.lit(label).alias("index"))
        tables.append(g)
    allg = pl.concat(tables, how="vertical_relaxed")
    pl.Config.set_tbl_rows(40)
    piv = allg.pivot(index="state", values=["mean", "win"], on="index")
    print(piv.select(["state"] + [c for c in piv.columns if c != "state"]))

    print("\n=== 单指数细看 (上证) ===")
    df = load_index("SH000001").join(reg, on="date", how="inner")
    print(df.group_by("state").agg([
        pl.len().alias("n"),
        pl.col("fwd_ret").mean().round(4).alias("mean"),
        pl.col("fwd_ret").median().round(4).alias("median"),
        (pl.col("fwd_ret") > 0).mean().round(3).alias("win"),
    ]).sort("mean", descending=True))

    print("\n=== 逐年稳健性: 上证在各状态下的年均收益 (只看有样本的年) ===")
    df = df.with_columns(pl.col("date").dt.year().alias("y"))
    yearly = df.group_by(["y", "state"]).agg([
        pl.len().alias("n"),
        pl.col("fwd_ret").mean().alias("mean"),
    ]).filter(pl.col("n") >= 5)
    for st in sorted(df["state"].unique()):
        sub = yearly.filter(pl.col("state") == st).sort("y")
        if sub.height >= 5:
            pos = (sub.filter(pl.col("mean") > 0)).height
            print(f"  {st}: {sub.height} 年, 其中 {pos} 年为正, "
                  f"中位年均 {sub['mean'].median():.4f}")

    print("\n=== 状态持续性 (每个状态的典型持续天数) ===")
    reg2 = reg.with_columns(pl.col("state").shift(1).alias("prev"))
    reg2 = reg2.with_columns(
        (pl.col("state") != pl.col("prev")).cum_sum().alias("grp"))
    dur = reg2.group_by(["state", "grp"]).agg(pl.len().alias("days"))
    print(dur.group_by("state").agg([
        pl.len().alias("段数"),
        pl.col("days").median().alias("中位持续"),
        pl.col("days").mean().round(1).alias("平均持续"),
        pl.col("days").max().alias("最长"),
    ]).sort("中位持续"))

    print("\n=== 风格判定有效性: 风格指数 vs 其他指数的超额 ===")
    idx_returns = {}
    for code, label in INDEXES.items():
        idx_returns[label] = load_index(code).rename({"fwd_ret": f"r_{label}"})
    base = idx_returns["上证"]
    for label in ("深证", "创业板"):
        base = base.join(idx_returns[label], on="date", how="inner")
    base = base.join(reg.select(["date", "style", "state"]), on="date", how="inner")
    base = base.with_columns([
        (pl.col("r_深证") - pl.col("r_上证")).alias("excess_sz"),
        (pl.col("r_创业板") - pl.col("r_上证")).alias("excess_cyb"),
    ])
    print("按风格分组, 未来10日相对上证的超额:")
    print(base.group_by("style").agg([
        pl.len().alias("n"),
        pl.col("excess_sz").mean().round(4).alias("深证超额均值"),
        pl.col("excess_cyb").mean().round(4).alias("创业板超额均值"),
        (pl.col("excess_cyb") > 0).mean().round(3).alias("创业板胜率"),
    ]).sort("n", descending=True))

    out = ROOT / "reports" / "market_regime" / "regime_index_validation.csv"
    allg.write_csv(out)
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()

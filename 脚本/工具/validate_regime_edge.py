#!/usr/bin/env python3
"""验证大盘状态机的择时价值 —— 按状态分组统计前瞻收益。

若状态机有效, 应看到:
  - S4/S5 (突破/趋势) 状态下的标的收益显著优于 S1/S6 (下跌/见顶);
  - S2/S3 (见底/准备) 介于两者之间 (反弹空间);
  - 状态之间有单调性, 而不是随机分布。

口径: 全历史含退市股票池, T 日收盘状态 → T+1 开盘买入 → 持有 N 日。
含成本 (双边 0.11% + 滑点 0.2%)。
"""
from __future__ import annotations
import sys

import argparse
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
DATA = ROOT / "external" / "tick-stock-panel" / "data"
REGIME = ROOT / "reports" / "market_regime" / "regime_daily.csv"

FEE = 0.0011 + 0.002   # 成本 + 滑点 (双边合计)


def load_panel() -> pl.DataFrame:
    """日K宽表: date × symbol 的次日开盘收益与 N 日收益。"""
    files = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    frames = []
    for f in files:
        d = pl.read_parquet(f, columns=["symbol", "date", "open", "close"])
        frames.append(d)
    df = pl.concat(frames, how="vertical_relaxed")
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))
    return df.sort(["symbol", "date"])


def forward_returns(df: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """T+1 开盘买入 → T+1+horizon 收盘卖出的收益 (含成本)。"""
    df = df.with_columns([
        pl.col("open").shift(-1).over("symbol").alias("next_open"),
        pl.col("close").shift(-(horizon + 1)).over("symbol").alias("exit_close"),
    ])
    df = df.filter(pl.col("next_open").is_not_null() & pl.col("exit_close").is_not_null())
    df = df.with_columns(
        (pl.col("exit_close") / pl.col("next_open") * (1 - FEE) - 1).alias("fwd_ret")
    )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--start", default="2012-01-01")
    args = ap.parse_args()

    print("加载日K ...", flush=True)
    df = load_panel()
    print(f"  {df.height} 行")

    reg = pl.read_csv(REGIME, try_parse_dates=True).select(
        ["date", "state", "pos_cap", "style"]).with_columns(pl.col("date").cast(pl.Date))
    df = df.join(reg, on="date", how="inner")
    df = df.filter(pl.col("date") >= pl.lit(args.start).str.to_date())
    print(f"  合并状态后 {df.height} 行, {df['date'].min()} ~ {df['date'].max()}")

    fwd = forward_returns(df, args.horizon)
    print(f"  前瞻收益样本 {fwd.height}")

    print(f"\n=== 各状态下等权个股 {args.horizon}日前瞻收益 ===")
    g = fwd.group_by("state").agg([
        pl.len().alias("样本数"),
        pl.col("fwd_ret").mean().alias("平均收益"),
        pl.col("fwd_ret").median().alias("中位收益"),
        pl.col("fwd_ret").quantile(0.1).alias("10%分位"),
        pl.col("fwd_ret").std().alias("标准差"),
    ]).sort("平均收益", descending=True)
    # 胜率
    win = fwd.group_by("state").agg(
        (pl.col("fwd_ret") > 0).mean().alias("胜率")).select(["state", "胜率"])
    g = g.join(win, on="state").with_columns(
        pl.col("平均收益").round(4), pl.col("中位收益").round(4),
        pl.col("10%分位").round(4), pl.col("标准差").round(4),
        pl.col("胜率").round(3),
    )
    pl.Config.set_tbl_rows(20)
    print(g)

    print(f"\n=== 基准: 全样本等权 ===")
    print(f"  平均 {fwd['fwd_ret'].mean():.4f}  中位 {fwd['fwd_ret'].median():.4f}  "
          f"胜率 {(fwd['fwd_ret'] > 0).mean():.3f}")

    # 按仓位上限加权的"组合收益" (用状态均值 × 仓位, 未实际选股)
    print(f"\n=== 状态 × 仓位上限 对照 ===")
    cap = reg.group_by("state").agg(pl.col("pos_cap").first())
    gm = g.select(["state", "平均收益", "胜率"]).join(cap, on="state")
    gm = gm.with_columns(
        (pl.col("平均收益") * pl.col("pos_cap")).alias("仓位贡献"),
        (pl.col("胜率") * pl.col("pos_cap")).alias("风险调整"),
    ).sort("仓位贡献", descending=True)
    print(gm.select(["state", "平均收益", "胜率", "pos_cap", "仓位贡献"]))

    # 风格验证: 各风格指数在各状态下的表现
    print(f"\n=== 风格判定验证 (风格强弱的指数, 按状态看其相对表现) ===")
    piv = reg.select(["date", "style"]).to_pandas()
    for style in ["sh", "sz", "cyb"]:
        sub = reg.filter(pl.col("style") == style)
        if sub.height:
            print(f"  当风格={style}: {sub.height} 天 ({sub['date'].min()} ~ {sub['date'].max()})")

    out = ROOT / "reports" / "market_regime" / f"regime_edge_h{args.horizon}.csv"
    g.write_csv(out)
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()

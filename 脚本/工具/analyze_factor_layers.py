#!/usr/bin/env python3
"""因子分层分析 (10 万小资金约束下)。

目的
----
数据修正后, 原 small_cap_trend 的选股条件在逐笔口径上跑输无条件基准
(策略 10 日均值 +0.12% / 胜率 45.7% vs 基准 +0.55% / 49.1%) —— 条件之间
互相抵消。本脚本换成「因子分层」口径来选因子: 按某个因子在**每日截面内**
做百分位排序, 每日取排名最前的 top_N 只等权持有, 直接回答
「小资金能买的池子里, 按什么因子选最赚」。

口径
----
- 股票池: 10 万小资金约束 —— 真实价 ≤ max_price 元 (买得起 1 手) 且
  20 日均成交额 ≥ min_amount_yi 亿元 (买得进卖得出)
- 排序: 每个交易日截面内对因子做百分位 rank, 只在池内排 (避免时间趋势
  影响分层, 也避免不同日期因子绝对值不可比)
- 收益: 信号日收盘 → N 个交易日后的收盘; 同时给出扣成本口径
  (往返: 佣金 0.025%×2 + 印花税 0.05% + 滑点 10bp×2 ≈ 0.35%)
- 样本内/外: 默认 2010-2018 样本内, 2019-2026 样本外, 防止挑因子挑到过拟合

用法:
    python 脚本/工具/analyze_factor_layers.py
    python 脚本/工具/analyze_factor_layers.py --top-n 5 --horizons 5,10,20
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP = ROOT / "external" / "tick-stock-panel"
ENRICHED = TSP / "data" / "kline_daily_enriched"

SOURCE_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume", "amount", "raw_close",
]

ROUND_TRIP_COST = 0.0035  # 双边佣金 0.05% + 印花税 0.05% + 双边滑点 0.20%
TRADING_DAYS = 252

FACTORS = [
    "mom_5d", "mom_20d", "mom_60d", "mom_120d",
    "rev_5d", "rev_20d",
    "dist_ma20", "dist_ma60", "dist_ma250",
    "vol_ratio_5d", "amount_ratio_20_60",
    "annual_vol_20d", "position_250d", "close_position",
    "amount_mean_20d_yi", "real_price",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def load_panel(start: str, end: str) -> pl.DataFrame:
    """读全部分区 → 长表。"""
    t0 = time.time()
    frames: list[pl.DataFrame] = []
    for path in sorted(ENRICHED.glob("date=*/part.parquet")):
        day = path.parent.name.removeprefix("date=")
        if day < start or day > end:
            continue
        df = pl.read_parquet(path, columns=SOURCE_COLUMNS)
        if not df.is_empty():
            frames.append(df)
    log(f"读取 {len(frames)} 个分区, {time.time() - t0:.1f}s")
    return pl.concat(frames, how="vertical_relaxed")


def add_factors(df: pl.DataFrame) -> pl.DataFrame:
    """按 symbol 计算候选因子 (全部只向后看, 不含未来数据)。"""
    sym = pl.col("symbol")
    close = pl.col("close")
    high = pl.col("high")
    low = pl.col("low")

    def roll(expr: pl.Expr, n: int, fn: str = "mean") -> pl.Expr:
        if fn == "mean":
            return expr.rolling_mean(n).over(sym)
        if fn == "std":
            return expr.rolling_std(n).over(sym)
        if fn == "max":
            return expr.rolling_max(n).over(sym)
        return expr.rolling_min(n).over(sym)

    ret1 = close / close.shift(1).over(sym) - 1.0
    ma20 = roll(close, 20)
    ma60 = roll(close, 60)
    ma250 = roll(close, 250)
    vol_ma5 = roll(pl.col("volume"), 5)
    amount_ma20 = roll(pl.col("amount"), 20)
    amount_ma60 = roll(pl.col("amount"), 60)
    high250 = roll(high, 250)
    low250 = roll(low, 250)
    ret_std20 = roll(ret1, 20, "std")

    return df.with_columns(
        # 动量族
        (close / close.shift(5).over(sym) - 1.0).alias("mom_5d"),
        (close / close.shift(20).over(sym) - 1.0).alias("mom_20d"),
        (close / close.shift(60).over(sym) - 1.0).alias("mom_60d"),
        (close / close.shift(120).over(sym) - 1.0).alias("mom_120d"),
        # 均值回复
        -(close / close.shift(5).over(sym) - 1.0).alias("rev_5d"),
        -(close / close.shift(20).over(sym) - 1.0).alias("rev_20d"),
        # 均线位置
        (close / ma20 - 1.0).alias("dist_ma20"),
        (close / ma60 - 1.0).alias("dist_ma60"),
        (close / ma250 - 1.0).alias("dist_ma250"),
        # 量能
        (pl.col("volume") / vol_ma5).alias("vol_ratio_5d"),
        (amount_ma20 / amount_ma60).alias("amount_ratio_20_60"),
        # 波动 / 位置
        (ret_std20 * (TRADING_DAYS ** 0.5)).alias("annual_vol_20d"),
        ((close - low250) / (high250 - low250).clip(lower_bound=1e-9)).alias("position_250d"),
        ((close - low) / (high - low).clip(lower_bound=1e-9)).alias("close_position"),
        # 流动性 (亿元) 与真实价
        (amount_ma20 / 1e8).alias("amount_mean_20d_yi"),
        pl.col("raw_close").alias("real_price"),
    )


def add_forwards(df: pl.DataFrame, horizons: tuple[int, ...]) -> pl.DataFrame:
    """前视收益: 信号日收盘 → N 日后收盘。"""
    sym = pl.col("symbol")
    exprs = [
        (pl.col("close").shift(-n).over(sym) / pl.col("close") - 1.0).alias(f"fwd_{n}d")
        for n in horizons
    ]
    return df.with_columns(exprs)


def add_pool_flag(df: pl.DataFrame, max_price: float, min_amount: float) -> pl.DataFrame:
    """小资金可买池标记 (真实价 ≤ 上限 且 20 日均额 ≥ 下限)。"""
    return df.with_columns(
        (
            (pl.col("real_price") > 0)
            & (pl.col("real_price") <= max_price)
            & (pl.col("amount_mean_20d_yi") >= min_amount)
        ).alias("in_pool")
    )


def add_daily_rank(df: pl.DataFrame, factor: str) -> pl.DataFrame:
    """截面百分位 rank (0~1, 越小越靠前); 只在池内排。"""
    return df.with_columns(
        pl.when(pl.col("in_pool"))
        .then(pl.col(factor).rank("average").over("date") / pl.len().over("date"))
        .otherwise(None)
        .alias("rank")
    )


def top_n_stats(df: pl.DataFrame, factor: str, horizon: int, top_n: int) -> dict:
    """每天取因子排名前 top_n 的等权组合收益 (含扣成本)。"""
    d = df.filter(pl.col("rank").is_not_null() & pl.col(f"fwd_{horizon}d").is_not_null())
    if d.is_empty():
        return {}
    picked = (
        d.with_columns(pl.col("rank").rank("ordinal").over("date").alias("pick"))
        .filter(pl.col("pick") <= top_n)
    )
    daily = picked.group_by("date").agg(pl.col(f"fwd_{horizon}d").mean().alias("ret"))
    if daily.is_empty():
        return {}
    rets = daily["ret"].drop_nulls()
    if rets.is_empty():
        return {}
    net = rets - ROUND_TRIP_COST
    return {
        "n_days": rets.len(),
        "mean": float(rets.mean()),
        "net_mean": float(net.mean()),
        "median": float(rets.median()),
        "win": float((rets > 0).mean()),
        "net_win": float((net > 0).mean()),
        "annualized": float(net.mean() * (TRADING_DAYS / horizon)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--max-price", type=float, default=50.0)
    parser.add_argument("--min-amount-yi", type=float, default=0.5)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--horizons", default="5,10,20")
    parser.add_argument("--split", default="2019-01-01", help="样本内外切分日")
    args = parser.parse_args()

    horizons = tuple(int(x) for x in args.horizons.split(","))

    df = load_panel(args.start, args.end)
    df = add_factors(df)
    df = add_forwards(df, horizons)
    df = add_pool_flag(df, args.max_price, args.min_amount_yi)

    pool = df.filter(pl.col("in_pool"))
    log(f"小资金池内: {pool.height:,} 行 / 全量 {df.height:,} 行 "
        f"(真实价 ≤ {args.max_price} 元, 20 日均额 ≥ {args.min_amount_yi} 亿)")

    log("")
    log("── 池内无条件基准 (等权持有 N 日) ──")
    log(f"{'持有':<8}{'均值':>10}{'中位':>10}{'胜率':>10}{'扣成本均值':>12}")
    for h in horizons:
        sub = pool.filter(pl.col(f"fwd_{h}d").is_not_null())
        if sub.is_empty():
            continue
        rets = sub[f"fwd_{h}d"]
        log(f"{h:<8}{rets.mean():>9.2%}{rets.median():>10.2%}"
            f"{(rets > 0).mean():>10.2%}{(rets.mean() - ROUND_TRIP_COST):>12.2%}")

    results = []
    for factor in FACTORS:
        df2 = add_daily_rank(df, factor)
        for h in horizons:
            stats = top_n_stats(df2, factor, h, args.top_n)
            if stats:
                results.append({"factor": factor, "horizon": h, **stats})

    log("")
    log(f"── 每日取因子 Top {args.top_n} 等权 (全样本) ──")
    log(f"{'因子':<22}{'持有':>6}{'原始均值':>11}{'扣成本':>11}{'扣成本胜率':>12}{'年化':>10}")
    for r in sorted(results, key=lambda r: -r["net_mean"]):
        log(f"{r['factor']:<22}{r['horizon']:>6}{r['mean']:>10.2%}"
            f"{r['net_mean']:>11.2%}{r['net_win']:>12.2%}{r['annualized']:>10.1%}")

    split = args.split
    log("")
    log(f"── 样本内 ( < {split} ) vs 样本外 ( ≥ {split} ) ──")
    log(f"{'因子':<22}{'持有':>6}{'样本内':>12}{'样本外':>12}{'外-内':>10}{'外年化':>10}")
    rows = []
    for factor in FACTORS:
        df2 = add_daily_rank(df, factor)
        for h in horizons:
            si = top_n_stats(df2.filter(pl.col("date") < split), factor, h, args.top_n)
            so = top_n_stats(df2.filter(pl.col("date") >= split), factor, h, args.top_n)
            if si and so:
                rows.append({
                    "factor": factor, "horizon": h,
                    "in_net": si["net_mean"], "out_net": so["net_mean"],
                    "out_win": so["net_win"], "out_ann": so["annualized"],
                })
    for r in sorted(rows, key=lambda r: -r["out_net"]):
        log(f"{r['factor']:<22}{r['horizon']:>6}{r['in_net']:>11.2%}"
            f"{r['out_net']:>12.2%}{r['out_net'] - r['in_net']:>10.2%}{r['out_ann']:>10.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

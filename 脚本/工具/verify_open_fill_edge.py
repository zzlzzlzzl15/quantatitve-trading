#!/usr/bin/env python3
"""验证「成交口径」对因子收益的决定性影响 (次日开盘 vs 当日收盘)。

为什么必须做这个实验
--------------------
上一轮因子分层 (脚本/工具/analyze_factor_layers2.py) 给出「按 20 日均成交额
排序 top5, 每 10 天调仓, 样本外年化 +17.7%」; 而 TSP 引擎真实回测
(open_t+1 撮合 + 真实成本) 给出样本外 **-6.9%**。两者矛盾, 必须定位原因。

怀疑点: **分层口径假设「信号日 T 收盘价成交」** —— 这在实盘里做不到
(信号是 T 日收盘后才产生的, 最早只能在 T+1 开盘成交)。A 股隔夜跳空
(尤其 T 日大涨的票次日常高开) 会让「T+1 开盘买入」系统性比「T 日收盘
买入」贵, 这笔差价在高换手下会被放大成巨大的年化差。

本脚本在 **完全相同的数据与选股逻辑** 下并排算两种口径:
  口径A (收盘): T 日收盘买入 → T+h 日收盘卖出
  口径B (开盘): T+1 日开盘买入 → T+h+1 日开盘卖出   ← 与引擎一致
并同时给出扣成本后的年化, 以及「池内随机等权」基准。

用法:
    python 脚本/工具/verify_open_fill_edge.py
    python 脚本/工具/verify_open_fill_edge.py --top-n 5 --horizon 10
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
ENRICHED = ROOT / "external" / "tick-stock-panel" / "data" / "kline_daily_enriched"

SOURCE_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume", "amount", "raw_close",
]

ROUND_TRIP_COST = 0.0035  # 双边佣金 0.05% + 印花税 0.05% + 双边滑点 0.20%
TRADING_DAYS = 252


def log(msg: str) -> None:
    print(msg, flush=True)


def load_panel(start: str, end: str) -> pl.DataFrame:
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
    sym = pl.col("symbol")
    close = pl.col("close")
    ret1 = close / close.shift(1).over(sym) - 1.0
    amount_ma20 = (pl.col("amount") / 1e8).rolling_mean(20).over(sym)
    ret_std20 = ret1.rolling_std(20).over(sym)
    return df.with_columns(
        amount_ma20.alias("amount_mean_20d_yi"),
        (ret_std20 * (TRADING_DAYS ** 0.5)).alias("annual_vol_20d"),
        pl.col("raw_close").alias("real_price"),
    )


def add_forward_legs(df: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """同时生成两种成交口径的前视收益。

    口径A (收盘): 信号日 T 收盘买入 → T+h 收盘卖出
    口径B (开盘): 信号日 T 的 **次日** 开盘买入 → T+h+1 开盘卖出
    """
    sym = pl.col("symbol")
    open_ = pl.col("open")
    close = pl.col("close")
    return df.with_columns(
        # A: 收盘口径
        (close.shift(-horizon).over(sym) / close - 1.0).alias("fwd_close"),
        # B: 次日开盘口径 (与引擎 matching=open_t+1 一致)
        (open_.shift(-(horizon + 1)).over(sym) / open_.shift(-1).over(sym) - 1.0).alias("fwd_open"),
        # 参考: 信号日收盘 → 次日开盘的「隔夜跳空」成本
        (open_.shift(-1).over(sym) / close - 1.0).alias("overnight_gap"),
    )


def add_pool_flag(df: pl.DataFrame, max_price: float, min_amount: float,
                  max_vol: float) -> pl.DataFrame:
    return df.with_columns(
        (
            (pl.col("real_price") > 0)
            & (pl.col("real_price") <= max_price)
            & (pl.col("amount_mean_20d_yi") >= min_amount)
            & (pl.col("annual_vol_20d") <= max_vol)
        ).alias("in_pool")
    )


def add_day_index(df: pl.DataFrame) -> pl.DataFrame:
    days = df["date"].unique().sort()
    mp = {d: i for i, d in enumerate(days.to_list())}
    return df.with_columns(pl.col("date").replace_strict(mp).alias("day_idx"))


def rank_in_pool(df: pl.DataFrame, factor: str) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("in_pool"))
        .then(pl.col(factor).rank("average").over("date"))
        .otherwise(None).alias("rank")
    )


def period_stats(d: pl.DataFrame, leg: str, horizon: int, top_n: int,
                 reb: int) -> dict:
    """每 reb 个交易日调一次仓, 每次取截面排名最前 top_n 只。"""
    sub = d.filter(pl.col("rank").is_not_null() & pl.col(leg).is_not_null())
    if sub.is_empty():
        return {}
    picked = (
        sub.filter(pl.col("day_idx") % reb == 0)
        .with_columns(pl.col("rank").rank("ordinal").over("date").alias("pick"))
        .filter(pl.col("pick") <= top_n)
    )
    if picked.is_empty():
        return {}
    g = picked.group_by("date").agg(pl.col(leg).mean().alias("ret"))
    rets = g["ret"].drop_nulls()
    if rets.is_empty():
        return {}
    net = rets - ROUND_TRIP_COST
    return {
        "n": rets.len(),
        "gross_mean": float(rets.mean()),
        "net_mean": float(net.mean()),
        "net_annual": float(net.mean() * (TRADING_DAYS / horizon)),
        "net_win": float((net > 0).mean()),
    }


def pool_benchmark(d: pl.DataFrame, leg: str) -> dict:
    """池内随机等权基准 (不按因子选股)。"""
    sub = d.filter(pl.col("in_pool") & pl.col(leg).is_not_null())
    if sub.is_empty():
        return {}
    g = sub.group_by("date").agg(pl.col(leg).mean().alias("ret"))
    rets = g["ret"].drop_nulls()
    if rets.is_empty():
        return {}
    net = rets - ROUND_TRIP_COST
    return {"net_mean": float(net.mean()), "net_win": float((net > 0).mean())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--split", default="2019-01-01")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--rebalance", type=int, default=10)
    parser.add_argument("--max-price", type=float, default=50.0)
    parser.add_argument("--min-amount-yi", type=float, default=0.5)
    parser.add_argument("--max-annual-vol", type=float, default=1.0)
    args = parser.parse_args()

    df = load_panel(args.start, args.end)
    df = add_factors(df)
    df = add_forward_legs(df, args.horizon)
    df = add_pool_flag(df, args.max_price, args.min_amount_yi, args.max_annual_vol)
    df = add_day_index(df)
    df = rank_in_pool(df, "amount_mean_20d_yi")

    split = args.split
    log("")
    log(f"池内行数: {df.filter(pl.col('in_pool')).height:,} / 全量 {df.height:,}")
    log(f"参数: top{args.top_n} 持有{args.horizon}日 每{args.rebalance}日调仓 "
        f"价≤{args.max_price}元 额≥{args.min_amount_yi}亿 波动≤{args.max_annual_vol}")
    log("")
    log("═" * 96)
    log("成交口径对照 (选股: 20日均成交额最大的 top N, 池内)")
    log("═" * 96)
    log(f"{'口径':<34}{'区间':<10}{'原始均值':>12}{'扣成本':>12}{'扣成本年化':>13}{'胜率':>9}")

    for leg, label in (("fwd_close", "A 收盘成交(分层原口径)"),
                       ("fwd_open", "B 次日开盘成交(引擎口径)")):
        for seg, seg_label in ((None, "全样本"), (split, "样本内"), (split, "样本外")):
            if seg is None:
                d = df
            elif seg == split:
                d = df.filter(pl.col("date") < date.fromisoformat(split))
            else:
                d = df.filter(pl.col("date") >= date.fromisoformat(split))
            st = period_stats(d, leg, args.horizon, args.top_n, args.rebalance)
            if not st:
                continue
            log(f"{label if seg is None else '':<34}{seg_label:<10}"
                f"{st['gross_mean']:>11.2%}{st['net_mean']:>12.2%}"
                f"{st['net_annual']:>13.1%}{st['net_win']:>9.1%}")
        log("")

    log("═" * 96)
    log("隔夜跳空 (信号日收盘 → 次日开盘) 的系统性成本")
    log("═" * 96)
    for seg, seg_label in ((None, "全样本"), (split, "样本内"), (split, "样本外")):
        if seg is None:
            d = df
        elif seg == split:
            d = df.filter(pl.col("date") < date.fromisoformat(split))
        else:
            d = df.filter(pl.col("date") >= date.fromisoformat(split))
        sub = d.filter(pl.col("in_pool") & pl.col("overnight_gap").is_not_null())
        gap = sub["overnight_gap"]
        log(f"  {seg_label:<8} 均值 {gap.mean():+.3%}  中位 {gap.median():+.3%}  "
            f"为负占比 {(gap < 0).mean():.1%}  (跳空高开→次日买入更贵)")

    log("")
    log("═" * 96)
    log("池内随机等权基准 (不选股, 只扣成本)")
    log("═" * 96)
    for leg, label in (("fwd_close", "A 收盘"), ("fwd_open", "B 次日开盘")):
        for seg, seg_label in ((None, "全样本"), (split, "样本内"), (split, "样本外")):
            if seg is None:
                d = df
            elif seg == split:
                d = df.filter(pl.col("date") < date.fromisoformat(split))
            else:
                d = df.filter(pl.col("date") >= date.fromisoformat(split))
            st = pool_benchmark(d, leg)
            if st:
                log(f"  {label:<10}{seg_label:<8} 扣成本均值 {st['net_mean']:+.3%}  "
                    f"胜率 {st['net_win']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

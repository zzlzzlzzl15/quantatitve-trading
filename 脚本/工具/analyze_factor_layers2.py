#!/usr/bin/env python3
"""因子选型 v2 (取代 analyze_factor_layers.py)。

v1 的两个不足:
  1. 样本内外切分时用字符串比较 date 列 → TypeError
  2. 只算了「每日取 topN 连续重叠持有」的收益, 没有真正的调仓周期与换手成本,
     会高估策略表现 (每日换仓的成本远高于每 N 日换一次)

v2 的口径:
  - 股票池: 10 万小资金约束 —— 真实价 ≤ max_price 元 (买得起 1 手) 且
    20 日均成交额 ≥ min_amount_yi 亿元 (买得进卖得出)
  - 排序: 每日截面内百分位 rank, 只在池内排
  - 调仓: 每 horizon 个交易日调仓一次 (day_idx % horizon == 0),
    调仓日取因子 top_n 并持有 horizon 天 —— 与真实回测的持有期一致
  - 成本: 每次调仓扣一次往返成本 (佣金 0.025%×2 + 印花税 0.05% + 滑点 10bp×2)
  - 样本内/外: 2010-2018 / 2019-2026, 防止挑因子挑到过拟合

用法:
    python 脚本/工具/analyze_factor_layers2.py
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

SINGLE_FACTORS = [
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
    """按 symbol 计算候选因子 (全部只向后看)。"""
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
        (close / close.shift(5).over(sym) - 1.0).alias("mom_5d"),
        (close / close.shift(20).over(sym) - 1.0).alias("mom_20d"),
        (close / close.shift(60).over(sym) - 1.0).alias("mom_60d"),
        (close / close.shift(120).over(sym) - 1.0).alias("mom_120d"),
        -(close / close.shift(5).over(sym) - 1.0).alias("rev_5d"),
        -(close / close.shift(20).over(sym) - 1.0).alias("rev_20d"),
        (close / ma20 - 1.0).alias("dist_ma20"),
        (close / ma60 - 1.0).alias("dist_ma60"),
        (close / ma250 - 1.0).alias("dist_ma250"),
        (pl.col("volume") / vol_ma5).alias("vol_ratio_5d"),
        (amount_ma20 / amount_ma60).alias("amount_ratio_20_60"),
        (ret_std20 * (TRADING_DAYS ** 0.5)).alias("annual_vol_20d"),
        ((close - low250) / (high250 - low250).clip(lower_bound=1e-9)).alias("position_250d"),
        ((close - low) / (high - low).clip(lower_bound=1e-9)).alias("close_position"),
        (amount_ma20 / 1e8).alias("amount_mean_20d_yi"),
        pl.col("raw_close").alias("real_price"),
    )


def add_forwards(df: pl.DataFrame, horizons: tuple[int, ...]) -> pl.DataFrame:
    sym = pl.col("symbol")
    exprs = [
        (pl.col("close").shift(-n).over(sym) / pl.col("close") - 1.0).alias(f"fwd_{n}d")
        for n in horizons
    ]
    return df.with_columns(exprs)


def add_pool_flag(df: pl.DataFrame, max_price: float, min_amount: float) -> pl.DataFrame:
    return df.with_columns(
        (
            (pl.col("real_price") > 0)
            & (pl.col("real_price") <= max_price)
            & (pl.col("amount_mean_20d_yi") >= min_amount)
        ).alias("in_pool")
    )


def add_day_index(df: pl.DataFrame) -> pl.DataFrame:
    """给每个交易日一个全局序号 (用于「每 N 日调仓一次」)。"""
    days = df["date"].unique().sort()
    mapping = {d: i for i, d in enumerate(days.to_list())}
    return df.with_columns(pl.col("date").replace_strict(mapping).alias("day_idx"))


def add_daily_rank(df: pl.DataFrame, score: pl.Expr) -> pl.DataFrame:
    """截面百分位 rank (0~1, 越小越靠前); 只在池内排。"""
    return df.with_columns(
        pl.when(pl.col("in_pool"))
        .then(score.rank("average").over("date") / pl.len().over("date"))
        .otherwise(None)
        .alias("rank")
    )


def rebalance_stats(df: pl.DataFrame, horizon: int, top_n: int) -> dict:
    """按「每 horizon 个交易日调仓一次」模拟组合 (最接近真实回测)。"""
    d = df.filter(pl.col("rank").is_not_null() & pl.col(f"fwd_{horizon}d").is_not_null())
    if d.is_empty():
        return {}
    reb_days = d.filter(pl.col("day_idx") % horizon == 0)
    if reb_days.is_empty():
        return {}
    picked = (
        reb_days.with_columns(pl.col("rank").rank("ordinal").over("date").alias("pick"))
        .filter(pl.col("pick") <= top_n)
    )
    daily = picked.group_by("date").agg(pl.col(f"fwd_{horizon}d").mean().alias("period_ret"))
    if daily.is_empty():
        return {}
    rets = daily["period_ret"].drop_nulls()
    if rets.is_empty():
        return {}
    gross_annual = float(rets.mean() / horizon * TRADING_DAYS)
    net_annual = gross_annual - ROUND_TRIP_COST * (TRADING_DAYS / horizon)
    return {
        "n_periods": rets.len(),
        "gross_annual": gross_annual,
        "net_annual": net_annual,
        "period_mean": float(rets.mean()),
        "net_win": float((rets > ROUND_TRIP_COST).mean()),
        "median": float(rets.median()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--max-price", type=float, default=50.0)
    parser.add_argument("--min-amount-yi", type=float, default=0.5)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--horizons", default="5,10,20")
    parser.add_argument("--split", default="2019-01-01")
    args = parser.parse_args()

    horizons = tuple(int(x) for x in args.horizons.split(","))
    split_day = date.fromisoformat(args.split)

    df = load_panel(args.start, args.end)
    df = add_factors(df)
    df = add_forwards(df, horizons)
    df = add_pool_flag(df, args.max_price, args.min_amount_yi)
    df = add_day_index(df)

    pool = df.filter(pl.col("in_pool"))
    log(f"小资金池内: {pool.height:,} 行 / 全量 {df.height:,} 行 "
        f"(真实价 ≤ {args.max_price} 元, 20 日均额 ≥ {args.min_amount_yi} 亿)")

    log("")
    log("── 池内不选股基准 (逐笔平均) ──")
    log(f"{'持有':<8}{'均值':>10}{'中位':>10}{'胜率':>10}{'扣成本均值':>12}")
    for h in horizons:
        sub = pool.filter(pl.col(f"fwd_{h}d").is_not_null())
        if sub.is_empty():
            continue
        rets = sub[f"fwd_{h}d"]
        log(f"{h:<8}{rets.mean():>9.2%}{rets.median():>10.2%}"
            f"{(rets > 0).mean():>10.2%}{(rets.mean() - ROUND_TRIP_COST):>12.2%}")

    results: list[dict] = []
    for factor in SINGLE_FACTORS:
        df2 = add_daily_rank(df, pl.col(factor))
        for h in horizons:
            s = rebalance_stats(df2, h, args.top_n)
            if s:
                results.append({"name": factor, "horizon": h, **s})

    log("")
    log(f"── 单因子: 每 {args.top_n} 只 / 每 N 日调仓 / 扣成本 ──")
    log(f"{'因子':<22}{'持有':>6}{'毛年化':>10}{'净年化':>10}{'净胜率':>10}{'期数':>8}")
    for r in sorted(results, key=lambda r: -r["net_annual"]):
        log(f"{r['name']:<22}{r['horizon']:>6}{r['gross_annual']:>9.1%}"
            f"{r['net_annual']:>10.1%}{r['net_win']:>10.1%}{r['n_periods']:>8}")

    log("")
    log(f"── 样本内 ( < {args.split} ) vs 样本外 ( ≥ {args.split} ) ──")
    log(f"{'因子':<22}{'持有':>6}{'内净年化':>11}{'外净年化':>11}{'外净胜率':>11}{'外期数':>9}")
    rows = []
    for factor in SINGLE_FACTORS:
        df2 = add_daily_rank(df, pl.col(factor))
        for h in horizons:
            si = rebalance_stats(df2.filter(pl.col("date") < split_day), h, args.top_n)
            so = rebalance_stats(df2.filter(pl.col("date") >= split_day), h, args.top_n)
            if si and so:
                rows.append({
                    "name": factor, "horizon": h,
                    "in_net": si["net_annual"], "out_net": so["net_annual"],
                    "out_win": so["net_win"], "out_n": so["n_periods"],
                })
    for r in sorted(rows, key=lambda r: -r["out_net"]):
        log(f"{r['name']:<22}{r['horizon']:>6}{r['in_net']:>10.1%}"
            f"{r['out_net']:>11.1%}{r['out_win']:>11.1%}{r['out_n']:>9}")

    log("")
    log("── 组合打分 (成交额↑ + 量能比↑ + 低波动↓) ──")
    log(f"{'权重(额/量/波)':<20}{'持有':>6}{'毛年化':>10}{'净年化':>10}{'净胜率':>10}  [内 / 外]")
    combos = [(1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1), (2, 1, 1), (1, 2, 1)]
    for wa, wv, wlow in combos:
        score = (
            wa * pl.col("amount_mean_20d_yi").log()
            + wv * pl.col("amount_ratio_20_60")
            - wlow * pl.col("annual_vol_20d")
        )
        df2 = add_daily_rank(df, score)
        for h in horizons:
            s = rebalance_stats(df2, h, args.top_n)
            if not s:
                continue
            si = rebalance_stats(df2.filter(pl.col("date") < split_day), h, args.top_n)
            so = rebalance_stats(df2.filter(pl.col("date") >= split_day), h, args.top_n)
            log(f"{f'{wa}/{wv}/{wlow}':<20}{h:>6}{s['gross_annual']:>9.1%}"
                f"{s['net_annual']:>10.1%}{s['net_win']:>10.1%}"
                f"   [内 {si['net_annual']:.1%} / 外 {so['net_annual']:.1%}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def day_index(df):
    days = df["date"].unique().sort()
    mp = {d: i for i, d in enumerate(days.to_list())}
    return df.with_columns(pl.col("date").replace_strict(mp).alias("day_idx"))


def rank_of(df, score):
    return df.with_columns(
        pl.when(pl.col("in_pool"))
        .then(score.rank("average").over("date") / pl.len().over("date"))
        .otherwise(None).alias("rank"))


def reb(df, h, n):
    """每 h 个交易日调仓一次, 调仓日取 top_n, 持有 h 天。"""
    d = df.filter(pl.col("rank").is_not_null() & pl.col(f"fwd_{h}d").is_not_null())
    if d.is_empty(): return {}
    r = d.filter(pl.col("day_idx") % h == 0)
    if r.is_empty(): return {}
    p = (r.with_columns(pl.col("rank").rank("ordinal").over("date").alias("pick"))
         .filter(pl.col("pick") <= n))
    g = p.group_by("date").agg(pl.col(f"fwd_{h}d").mean().alias("ret"))
    if g.is_empty(): return {}
    rets = g["ret"].drop_nulls()
    if rets.is_empty(): return {}
    gross = float(rets.mean() / h * TD)
    return {"n": rets.len(), "gross": gross, "net": gross - RT * (TD / h),
            "win": float((rets > RT).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-04")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--max-price", type=float, default=50.0)
    ap.add_argument("--min-amount-yi", type=float, default=0.5)
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--split", default="2019-01-01")
    a = ap.parse_args()
    hs = tuple(int(x) for x in a.horizons.split(","))
    cut = date.fromisoformat(a.split)

    df = load_panel(a.start, a.end)
    df = add_factors(df)
    df = add_forwards(df, hs)
    df = add_pool_flag(df, a.max_price, a.min_amount_yi)
    df = day_index(df)
    pool = df.filter(pl.col("in_pool"))
    log(f"池内 {pool.height:,} 行 / 全量 {df.height:,} 行")

    log("")
    log("── 池内不选股基准 (逐笔平均) ──")
    log(f"{'持有':<8}{'均值':>10}{'中位':>10}{'胜率':>10}{'扣成本':>10}")
    for h in hs:
        s = pool.filter(pl.col(f"fwd_{h}d").is_not_null())
        if s.is_empty(): continue
        r = s[f"fwd_{h}d"]
        log(f"{h:<8}{r.mean():>9.2%}{r.median():>10.2%}"
            f"{(r > 0).mean():>10.2%}{r.mean() - RT:>10.2%}")

    rows = []
    for f in FACTORS:
        d2 = rank_of(df, pl.col(f))
        for h in hs:
            s = reb(d2, h, a.top_n)
            i_ = reb(d2.filter(pl.col("date") < cut), h, a.top_n)
            o_ = reb(d2.filter(pl.col("date") >= cut), h, a.top_n)
            if s and i_ and o_:
                rows.append({"f": f, "h": h, "gross": s["gross"], "net": s["net"],
                             "win": s["win"], "in_net": i_["net"], "out_net": o_["net"],
                             "out_win": o_["win"], "n": o_["n"]})

    log("")
    log(f"── 单因子 (每 {a.top_n} 只 / 每 N 日调仓 / 扣成本) ──")
    log(f"{'因子':<22}{'持':>5}{'毛年化':>10}{'净年化':>10}{'净胜率':>9}")
    for r in sorted(rows, key=lambda x: -x["net"]):
        log(f"{r['f']:<22}{r['h']:>5}{r['gross']:>9.1%}{r['net']:>10.1%}{r['win']:>9.1%}")

    log("")
    log(f"── 样本内 (< {a.split}) vs 样本外 (>= {a.split}) ──")
    log(f"{'因子':<22}{'持':>5}{'内净年化':>11}{'外净年化':>11}{'外净胜率':>11}{'外期数':>8}")
    for r in sorted(rows, key=lambda x: -x["out_net"]):
        log(f"{r['f']:<22}{r['h']:>5}{r['in_net']:>10.1%}{r['out_net']:>11.1%}"
            f"{r['out_win']:>11.1%}{r['n']:>8}")

    log("")
    log("── 组合打分 (成交额^ + 量能比^ - 低波动) ──")
    log(f"{'额/量/波':<12}{'持':>5}{'毛年化':>10}{'净年化':>10}{'净胜率':>9}  [内 / 外]")
    for wa, wv, wl in [(1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1), (2, 1, 1), (1, 2, 1)]:
        score = (wa * pl.col("amount_mean_20d_yi").log()
                 + wv * pl.col("amount_ratio_20_60")
                 - wl * pl.col("annual_vol_20d"))
        d2 = rank_of(df, score)
        for h in hs:
            s = reb(d2, h, a.top_n)
            if not s: continue
            i_ = reb(d2.filter(pl.col("date") < cut), h, a.top_n)
            o_ = reb(d2.filter(pl.col("date") >= cut), h, a.top_n)
            log(f"{f'{wa}/{wv}/{wl}':<12}{h:>5}{s['gross']:>9.1%}{s['net']:>10.1%}"
                f"{s['win']:>9.1%}  [内 {i_['net']:.1%} / 外 {o_['net']:.1%}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""信号预测力分析 (独立于回测引擎)。

直接用 enriched parquet 复算策略的入场条件, 统计「信号出现后」的前视收益
分布, 与无条件基准对比, 回答: 信号本身有没有 alpha?

前视收益口径 (与回测引擎的 open_t+1 一致):
  买入价 = 信号日的**下一个交易日**开盘价
  卖出价 = 信号日 + N 个交易日的收盘价
  N ∈ {1, 3, 5, 10, 20}

用法:
    python 脚本/工具/analyze_signal_edge.py --strategy small_cap_trend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP = ROOT / "external" / "tick-stock-panel"
ENRICHED = TSP / "data" / "kline_daily_enriched"

HORIZONS = (1, 3, 5, 10, 20)


def log(msg: str) -> None:
    print(msg, flush=True)


def load_all() -> pl.DataFrame:
    files = sorted(ENRICHED.glob("date=*/part.parquet"))
    frames = [
        pl.read_parquet(p, columns=[
            "symbol", "date", "open", "high", "low", "close",
            "volume", "amount", "raw_close",
        ])
        for p in files
    ]
    log(f"读取 {len(files)} 个分区")
    return pl.concat(frames, how="vertical_relaxed").sort(["symbol", "date"])


def add_features(df: pl.DataFrame) -> pl.DataFrame:
    sym = pl.col("symbol")
    close = pl.col("close")
    ret = close.pct_change().over(sym)
    return df.with_columns(
        [
            close.rolling_mean(20).over(sym).alias("ma20"),
            close.rolling_mean(60).over(sym).alias("ma60"),
            (close / close.shift(20).over(sym) - 1.0).alias("momentum_20d"),
            (pl.col("volume") / pl.col("volume").rolling_mean(5).over(sym)).alias("vol_ratio_5d"),
            (ret.std(20).over(sym) * (252 ** 0.5)).alias("annual_vol_20d"),
            (pl.col("amount").rolling_mean(20).over(sym) / 1e8).alias("amount_mean_20d"),
            (
                (close - pl.col("low").rolling_min(240).over(sym))
                / (pl.col("high").rolling_max(240).over(sym) - pl.col("low").rolling_min(240).over(sym))
            ).alias("position_240d"),
        ]
    )


def add_forwards(df: pl.DataFrame, horizons=HORIZONS) -> pl.DataFrame:
    """前视收益: 次日开盘买入 → +N 日收盘卖出。"""
    sym = pl.col("symbol")
    exprs: list[pl.Expr] = [
        pl.col("open").shift(-1).over(sym).alias("next_open"),
    ]
    for n in horizons:
        exprs.append(
            (pl.col("close").shift(-n).over(sym) / pl.col("open").shift(-1).over(sym) - 1.0)
            .alias(f"fwd_{n}d")
        )
    return df.with_columns(exprs)


def summarize(label: str, frame: pl.DataFrame, horizons=HORIZONS) -> None:
    log("")
    log(f"── {label} ── 样本 {frame.height}")
    log(f"{'持有':>6}{'均值':>10}{'中位':>10}{'胜率':>9}{'标准差':>10}{'累计(逐笔)':>12}")
    for n in horizons:
        col = f"fwd_{n}d"
        sub = frame.filter(pl.col(col).is_not_null())
        if sub.is_empty():
            continue
        values = sub[col]
        mean = float(values.mean())
        median = float(values.median())
        win = float((values > 0).mean())
        std = float(values.std() or 0.0)
        # 逐笔平均收益的复合 (仅示意, 非严格组合)
        compound = float((1 + values).prod().to_list()[0] ** (1.0 / max(values.len(), 1)) - 1) \
            if hasattr(values, "prod") else float(values.mean())
        log(f"{n:>5}日{mean:>10.2%}{median:>10.2%}{win:>9.1%}{std:>10.2%}{compound:>12.2%}")


def yearly_breakdown(frame: pl.DataFrame, horizon: int = 10) -> None:
    col = f"fwd_{horizon}d"
    log("")
    log(f"── 分年度 (持有 {horizon} 日) ──")
    log(f"{'年份':>6}{'信号数':>9}{'均值':>10}{'中位':>10}{'胜率':>9}")
    for (year,), part in frame.with_columns(pl.col("date").dt.year().alias("year")).partition_by(
        "year", as_dict=True
    ).items():
        sub = part.filter(pl.col(col).is_not_null())
        if sub.is_empty():
            continue
        log(
            f"{year:>6}{sub.height:>9}{float(sub[col].mean()):>10.2%}"
            f"{float(sub[col].median()):>10.2%}{float((sub[col] > 0).mean()):>9.1%}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--min-amount-yi", type=float, default=0.5)
    parser.add_argument("--max-price", type=float, default=50.0)
    parser.add_argument("--min-momentum", type=float, default=0.05)
    parser.add_argument("--min-vol-ratio", type=float, default=0.9)
    parser.add_argument("--max-annual-vol", type=float, default=0.9)
    parser.add_argument("--max-position", type=float, default=0.85)
    parser.add_argument("--trend-ma", type=int, default=60)
    args = parser.parse_args()

    df = load_all()
    df = add_features(df)
    df = add_forwards(df)
    df = df.filter(
        (pl.col("date") >= pl.lit(args.start).str.to_date())
        & (pl.col("date") <= pl.lit(args.end).str.to_date())
    )

    entry = (
        (pl.col("amount_mean_20d") >= args.min_amount_yi)
        & (pl.col("raw_close") > 0)
        & (pl.col("raw_close") <= args.max_price)
        & (pl.col("close") > pl.col(f"ma{args.trend_ma}"))
        & (pl.col("momentum_20d") >= args.min_momentum)
        & (pl.col("vol_ratio_5d") >= args.min_vol_ratio)
        & (pl.col("annual_vol_20d") <= args.max_annual_vol)
        & (pl.col("position_240d") <= args.max_position)
    )
    signal = df.filter(entry)
    base = df.filter(pl.col("ma60").is_not_null())

    summarize(f"策略信号 (n={signal.height})", signal)
    summarize(f"无条件基准 (MA60 有效, n={base.height})", base)
    yearly_breakdown(signal, 10)

    # 分条件消融: 逐条去掉一个条件看信号质量变化
    log("")
    log("── 条件消融 (持有 10 日均值 / 胜率) ──")
    conditions = {
        "amount>=0.5亿": pl.col("amount_mean_20d") >= args.min_amount_yi,
        "raw<=50": (pl.col("raw_close") > 0) & (pl.col("raw_close") <= args.max_price),
        "close>ma60": pl.col("close") > pl.col(f"ma{args.trend_ma}"),
        "mom>=5%": pl.col("momentum_20d") >= args.min_momentum,
        "volratio>=0.9": pl.col("vol_ratio_5d") >= args.min_vol_ratio,
        "annvol<=0.9": pl.col("annual_vol_20d") <= args.max_annual_vol,
        "pos240<=0.85": pl.col("position_240d") <= args.max_position,
    }
    log(f"{'条件':>18}{'信号数':>9}{'均值10日':>12}{'胜率':>9}")
    for name, cond in conditions.items():
        sub = base.filter(cond)
        col = "fwd_10d"
        vals = sub.filter(pl.col(col).is_not_null())
        if vals.is_empty():
            continue
        log(f"{name:>18}{vals.height:>9}{float(vals[col].mean()):>12.2%}{float((vals[col] > 0).mean()):>9.1%}")
    # 全部条件
    vals = signal.filter(pl.col("fwd_10d").is_not_null())
    log(f"{'全部条件':>18}{vals.height:>9}{float(vals['fwd_10d'].mean()):>12.2%}{float((vals['fwd_10d'] > 0).mean()):>9.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

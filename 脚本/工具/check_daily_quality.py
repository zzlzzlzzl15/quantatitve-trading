"""日线数据体检: 统计 open/high/low/close 的口径错误范围。

检查项:
  1. open 越界: open 不在 [low, high] 区间内的行 (open 被重复复权的直接症状)
  2. close 跳空: 日收益率 < -20% 的行 (除权跳空 → 因子污染信号)
  3. raw_close 还原一致性: raw_close / close 是否在合理区间
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP = ROOT / "external" / "tick-stock-panel"
ENRICHED = TSP / "data" / "kline_daily_enriched"


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> int:
    files = sorted(ENRICHED.glob("date=*/part.parquet"))
    log(f"扫描 {len(files)} 个分区 ...")

    total_rows = 0
    open_out = 0
    gap_down = 0
    ratio_rows = 0
    ratio_sum = 0.0
    ratio_sq = 0.0
    bad_samples = []
    gap_samples = []
    symbol_open_bad: dict[str, int] = {}

    for path in files:
        df = pl.read_parquet(path, columns=[
            "symbol", "date", "open", "high", "low", "close", "raw_close",
        ]).sort(["symbol", "date"])
        if df.is_empty():
            continue
        total_rows += df.height

        bad = df.filter(
            (pl.col("open") < pl.col("low") * 0.999)
            | (pl.col("open") > pl.col("high") * 1.001)
            | (pl.col("open") <= 0)
        )
        if bad.height:
            open_out += bad.height
            for s, n in bad.group_by("symbol").agg(pl.len().alias("n")).iter_rows():
                symbol_open_bad[s] = symbol_open_bad.get(s, 0) + n
            if len(bad_samples) < 5:
                bad_samples.extend(bad.head(5 - len(bad_samples)).to_dicts())

        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("ret")
        )
        gap = df.filter(pl.col("ret") < -0.20)
        if gap.height:
            gap_down += gap.height
            if len(gap_samples) < 5:
                gap_samples.extend(gap.head(5 - len(gap_samples)).to_dicts())

        ratio = df.select((pl.col("raw_close") / pl.col("close")).alias("r"))["r"].drop_nulls()
        if ratio.len():
            ratio_rows += ratio.len()
            ratio_sum += float(ratio.sum())
            ratio_sq += float((ratio ** 2).sum())

    log("")
    log(f"总行数: {total_rows:,}")
    log(f"open 越界行: {open_out:,} ({open_out / max(total_rows, 1):.2%})  "
        f"涉及股票: {len(symbol_open_bad):,}")
    log(f"close 日跌幅 >20% 行: {gap_down:,} ({gap_down / max(total_rows, 1):.2%})")
    mean_ratio = ratio_sum / max(ratio_rows, 1)
    var_ratio = ratio_sq / max(ratio_rows, 1) - mean_ratio ** 2
    log(f"raw_close/close: 均值 {mean_ratio:.4f} 标准差 {var_ratio ** 0.5:.4f}")
    log("")
    log("open 越界样例:")
    for row in bad_samples:
        log(f"   {row}")
    log("close 跳空样例:")
    for row in gap_samples:
        log(f"   {row}")
    if symbol_open_bad:
        top = sorted(symbol_open_bad.items(), key=lambda kv: -kv[1])[:10]
        log("")
        log("open 越界最多的股票:")
        for s, n in top:
            log(f"   {s}: {n} 行")
    return 0


if __name__ == "__main__":
    sys.exit(main())

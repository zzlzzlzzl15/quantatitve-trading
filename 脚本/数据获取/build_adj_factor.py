"""从已导入的 TSP parquet 反推除权因子, 写入 data/adj_factor/all.parquet.

背景
----
TSP 的 adj_factor 数据集是「事件级增量比值」, 列契约 symbol/trade_date/ex_factor:
ex_factor = 每次除权事件的 pre/post 比值 (个股级, 非累积)。
indicators.pipeline._apply_adj_factor 用正序 cum_prod 重建前复权价:

    adjusted(t) = raw(t) × cum_factor(t) / total_cumprod

akshare 的 factor 列 (fetch_akshare_data.py) 是事件级 step function 的
「累积前复权因子」, 且归一化到最新交易日 = 1.0:

    前复权价 = 原始价 / ak_factor

两者可互相反推。设 cum_factor 为 ex_factor 的正序累积, 则

    adjusted(t) = raw(t) / ak_factor(t)
               = raw(t) × cum_factor(t) / total
    ⇒ cum_factor(t) = total / ak_factor(t)
    ⇒ ex_factor(t) = cum_factor(t) / cum_factor(t-1)
                    = ak_factor(t-1) / ak_factor(t)

ak_factor 是 step function → 只有除权事件日 ex_factor ≠ 1, 其余交易日恒为 1,
因此只需保留 ex_factor 与 1 有差异的行。

ak_factor 从 parquet 直接恢复 (无往返误差):
    ak_factor = raw_close / close      (raw_close = close_qfq × ak_factor)

用法
----
    python 脚本/工具/build_adj_factor.py
    python 脚本/工具/build_adj_factor.py --dst external/tick-stock-panel/data
"""

from __future__ import annotations
import sys

import argparse
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
DEFAULT_DST = ROOT / "external" / "tick-stock-panel" / "data"

# ex_factor 与 1 的差异超过此阈值才认为是除权事件 (ak_factor 恢复误差 ~1e-15)
EVENT_TOL = 1e-9


def log(msg: str) -> None:
    print(f"[adj_factor] {msg}", flush=True)


def build(dst: Path) -> pl.DataFrame:
    """扫描 enriched 分区, 还原 ak_factor 并反推 ex_factor 事件。"""
    enriched = dst / "kline_daily_enriched"
    if not enriched.is_dir():
        raise SystemExit(f"缺少 enriched 目录: {enriched}")

    t0 = time.time()
    scanned = (
        pl.scan_parquet(str(enriched / "**" / "*.parquet"))
        .select(["symbol", "date", "close", "raw_close"])
        .collect()
    )
    log(f"扫描 enriched: {scanned.height} 行, 耗时 {time.time() - t0:.1f}s")

    # ak_factor 恢复 + 归一化到最新 = 1.0 (akshare qfq 语义)
    df = scanned.with_columns(
        (pl.col("raw_close") / pl.col("close")).alias("ak_factor")
    ).filter(
        pl.col("ak_factor").is_finite() & (pl.col("ak_factor") > 0)
    ).sort(["symbol", "date"])

    df = df.with_columns(
        pl.col("ak_factor").shift(1).over("symbol").alias("_prev_ak_factor")
    ).with_columns(
        (pl.col("_prev_ak_factor") / pl.col("ak_factor")).alias("ex_factor")
    )

    events = (
        df.filter(
            pl.col("_prev_ak_factor").is_not_null()
            & ((pl.col("ex_factor") - 1.0).abs() > EVENT_TOL)
        )
        .select(
            pl.col("symbol"),
            pl.col("date").alias("trade_date"),
            pl.col("ex_factor"),
        )
        .sort(["symbol", "trade_date"])
    )

    log(
        f"除权事件: {events.height} 条, 覆盖 {events['symbol'].n_unique() if events.height else 0} 只标的"
    )
    if events.height:
        sample = events.filter(pl.col("symbol") == "600519.SH").head(5)
        log(f"样本 (600519.SH): {sample.to_dicts()}")
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="反推除权因子并写入 TSP")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST, help="TSP data 目录")
    args = parser.parse_args()

    events = build(args.dst)
    out = args.dst / "adj_factor" / "all.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    events.write_parquet(out, compression="zstd")
    log(f"已写入 {out} ({events.height} 行)")

    # 契约自检: 列名与类型必须与 indicators.pipeline._apply_adj_factor 期望一致
    check = pl.read_parquet(out)
    assert check.columns == ["symbol", "trade_date", "ex_factor"], check.columns
    assert check.schema["trade_date"] == pl.Date, check.schema["trade_date"]
    assert check.schema["ex_factor"] == pl.Float64, check.schema["ex_factor"]
    log("契约自检通过: symbol/trade_date(Date)/ex_factor(Float64)")


if __name__ == "__main__":
    main()

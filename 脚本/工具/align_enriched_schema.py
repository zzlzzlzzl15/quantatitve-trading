"""对齐 TSP enriched 分区的 schema (官方 15 列)。

背景
----
后端行情刷新 (quote_service / tickflow repository) 会用实时数据源重写最新若干
交易日分区, 但只写 12 列基础列, 缺:

    turnover_rate, consecutive_limit_ups, consecutive_limit_downs

而导入脚本写的是官方 ENRICHED_STORAGE_COLS 15 列。两种 schema 混在同一目录时,
polars 的 glob 扫描无法得到统一 schema → 矩阵加载失败, 回测/选股无法启动。

本脚本把列数不足的分区补齐到官方 15 列:
  - turnover_rate: 无流通股本历史, 不可回推 → null (与官方列注释一致)
  - consecutive_limit_ups / consecutive_limit_downs: 复用 import_akshare_to_tsp
    的 enrich() 重算 (该实现已与 TSP 官方 compute_limit_signals 逐行交叉验证,
    24415/24415 行完全一致)

重算窗口取目标日前 120 自然日; 上市日从 instruments.listing_date 传入
(listing_override), 避免「局部窗口首行」被误当成上市日而废掉涨停判定。

幂等: 已达 15 列的分区直接跳过, 可反复运行。
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT / "scripts"))

from quantlab.tools.import_akshare_to_tsp import enrich, load_stock_names  # noqa: E402

TSP = ROOT / "external" / "tick-stock-panel"
DATA = TSP / "data"

# 官方 ENRICHED_STORAGE_COLS (backend/app/indicators/pipeline.py)
OFFICIAL_COLS = [
    "symbol", "date", "open", "high", "low", "close", "volume", "amount",
    "raw_close", "raw_high", "raw_low", "turnover_rate",
    "consecutive_limit_ups", "consecutive_limit_downs", "quote_ts",
]

WINDOW_DAYS = 120


def log(msg: str) -> None:
    print(msg, flush=True)


def partition_files(root: Path) -> dict[date, Path]:
    out: dict[date, Path] = {}
    for path in root.glob("date=*/part.parquet"):
        try:
            d = date.fromisoformat(path.parent.name.removeprefix("date="))
        except ValueError:
            continue
        out[d] = path
    return out


def load_listing() -> dict[str, date]:
    """symbol → 上市日 (取自 instruments, 即数据集内首个交易日)。"""
    inst = pl.read_parquet(DATA / "instruments" / "part.parquet")
    pairs = inst.select(["symbol", "listing_date"]).unique(subset=["symbol"])
    return {
        s: d
        for s, d in zip(pairs["symbol"].to_list(), pairs["listing_date"].to_list(), strict=True)
        if d is not None
    }


def kind_of(symbol: str) -> str:
    """指数 symbol (5 个) 判为 index, 其余为 stock。"""
    return "index" if symbol in {
        "000001.SH", "000300.SH", "000905.SH", "399001.SZ", "399006.SZ",
    } else "stock"


def build_input(frame: pl.DataFrame) -> pl.DataFrame:
    """parquet 分区 → enrich() 需要的输入列。"""
    return frame.with_columns(
        pl.col("symbol").map_elements(kind_of, return_dtype=pl.Utf8).alias("kind"),
        pl.col("symbol").str.slice(0, 6).alias("code"),
    ).select(
        "symbol", "code", "kind", "date", "open", "high", "low", "close",
        "volume", "amount", "raw_close", "raw_high", "raw_low",
    )


def read_aligned(path: Path) -> pl.DataFrame:
    """读分区并把列数不足的补成官方 15 列 (缺失列填 null)。"""
    frame = pl.read_parquet(path)
    if len(frame.columns) == len(OFFICIAL_COLS):
        return frame
    for col in OFFICIAL_COLS:
        if col not in frame.columns:
            frame = frame.with_columns(pl.lit(None).alias(col))
    return frame.select(OFFICIAL_COLS)


def align(root: Path, is_st: dict[str, bool], listing: dict[str, date]) -> int:
    files = partition_files(root)
    bad: list[date] = []
    for d, path in sorted(files.items()):
        if len(pl.read_parquet(path).columns) != len(OFFICIAL_COLS):
            bad.append(d)
    if not bad:
        log(f"{root.name}: {len(files)} 个分区 schema 已统一, 无需处理")
        return 0

    log(f"{root.name}: {len(files)} 个分区, {len(bad)} 个列数不足 → 补齐")
    fixed = 0
    for target in bad:
        # 窗口: 目标日往前 120 自然日 (含)
        start = target - timedelta(days=WINDOW_DAYS)
        parts = [
            read_aligned(path)
            for d, path in sorted(files.items())
            if start <= d <= target
        ]
        if not parts:
            log(f"  !! {target}: 窗口内无数据, 跳过")
            continue
        window = pl.concat(parts, how="vertical_relaxed")
        enriched = enrich(build_input(window), is_st, listing)
        computed = enriched.select(
            "symbol", "date", "consecutive_limit_ups", "consecutive_limit_downs",
        )
        target_frame = pl.read_parquet(files[target])
        merged = (
            target_frame.join(computed, on=["symbol", "date"], how="left")
            .with_columns(pl.lit(None, dtype=pl.Float64).alias("turnover_rate"))
            .select(OFFICIAL_COLS)
        )
        merged.write_parquet(files[target], compression="zstd")
        fixed += 1
        log(
            f"  {target}: {merged.height} 行 → {len(merged.columns)} 列 "
            f"(连板 max={merged['consecutive_limit_ups'].max()})"
        )
    return fixed


def main() -> int:
    names = load_stock_names()
    is_st = {s: bool(v.get("is_st")) for s, v in names.items()}
    listing = load_listing()
    log(f"上市日表: {len(listing)} 条; ST 表: {len(is_st)} 条")
    total = 0
    for name in ("kline_daily_enriched", "kline_index_enriched"):
        total += align(DATA / name, is_st, listing)
    log(f"共修复 {total} 个分区")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

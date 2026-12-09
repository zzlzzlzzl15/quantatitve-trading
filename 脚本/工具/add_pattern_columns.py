"""给 TSP enriched 分区补上 9 个形态列 (pat_*)。

背景
----
TSP 的形态引擎 (backend/app/indicators/patterns.py) 产出 9 个 0/1 形态列
(pat_volume_surge_up / pat_ma_bull_alignment / …)。这些列无法在矩阵上现算
(判定依赖滚动窗口与量比), 官方路径是「在面板上算出后随矩阵字段注入」。

但回测侧的矩阵缓存 profile (backend/app/backtest/strategy.py
build_matrix_cache_profile) 会把 **所有** matrix_native 策略的依赖合并成
一个策略无关的字段集, 其中含形态列 → 矩阵加载器按「parquet 直读」去找这些
列, 找不到就报:

    matrix parquet fields unavailable: ['pat_low_backtrace_increase', ...]

即: 只要策略库里存在一个依赖形态列的 matrix_native 策略, 其它策略的回测
也会被卡住。

本脚本按官方 patterns.py 的表达式口径 (build_mid_exprs / build_pattern_exprs)
在本地算一次形态列, 写回 enriched 分区, 使 parquet 自带形态列 → 缓存
profile 要求的字段全部可直读。

口径对齐
--------
完全复用官方表达式:
  - 中间列: build_mid_exprs() —— 前 5 日均量 / 量比 / MA250 / 60 日高低 /
    唐奇安上轨 / 平台横盘高点 / 已收盘根数
  - 形态列: build_pattern_exprs(amount_available=True) —— 9 个形态判定
  - 指标列: prev_close / ma5 / ma10 / ma20 / vol_ma5 与 TSP 指标口径一致

所有表达式只向后看 (shift(1) / rolling), 不含未来数据。

内存策略
--------
全量 1457 万行一次性驻留内存过大, 因此分两轮:

1. 计算轮: 按 symbol 分块 (形态判定不跨股票), 每块用 lazy scan 谓词下推
   只取该块的行, 算完立即按 date 分区落到缓存目录。
2. 写回轮: 逐个原分区 join 对应的缓存日分区, 峰值内存只有一个交易日。

缓存目录: data/.pat_cache/date=YYYY-MM-DD/part.parquet
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP = ROOT / "external" / "tick-stock-panel"
DATA = TSP / "data"

sys.path.insert(0, str(TSP / "backend"))
sys.path.insert(0, str(TSP / "packages" / "tivelo-market-cn" / "src"))
sys.path.insert(0, str(TSP / "packages" / "tivelo-contracts" / "src"))
sys.path.insert(0, str(TSP / "packages" / "tivelo-data" / "src"))
sys.path.insert(0, str(TSP / "packages" / "tivelo-backtest" / "src"))
sys.path.insert(0, str(TSP / "packages" / "tivelo-extensions" / "src"))

from app.indicators.patterns import (  # noqa: E402
    PATTERN_COLUMNS,
    build_mid_exprs,
    build_pattern_exprs,
)

CACHE = DATA / ".pat_cache"
BLOCK_SIZE = 400  # 每块处理的股票数

SOURCE_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume", "amount",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def indicator_exprs() -> dict[str, pl.Expr]:
    """TSP 指标列 (形态判定的直接依赖)。"""
    close = pl.col("close")
    volume = pl.col("volume")
    return {
        "prev_close": close.shift(1).over("symbol"),
        "ma5": close.rolling_mean(5).over("symbol"),
        "ma10": close.rolling_mean(10).over("symbol"),
        "ma20": close.rolling_mean(20).over("symbol"),
        "vol_ma5": volume.rolling_mean(5).over("symbol"),
    }


def compute_block(block: pl.DataFrame) -> pl.DataFrame:
    """算一个 symbol 块的 9 个形态列。"""
    exprs = {**indicator_exprs(), **build_mid_exprs()}
    # Polars 1.44 不再接受 with_columns(dict), 需显式 alias
    frame = block.with_columns([e.alias(name) for name, e in exprs.items()])
    pattern_exprs = build_pattern_exprs(amount_available=True)
    frame = frame.with_columns([e.alias(name) for name, e in pattern_exprs.items()])
    return frame.select("symbol", "date", *PATTERN_COLUMNS)


def collect_symbols(enriched_dir: Path) -> list[str]:
    """扫全部分区取标的清单。"""
    symbols: set[str] = set()
    for path in sorted(enriched_dir.glob("date=*/part.parquet")):
        symbols.update(pl.read_parquet(path, columns=["symbol"])["symbol"].unique().to_list())
    return sorted(symbols)


def read_block(enriched_dir: Path, symbols: list[str]) -> pl.DataFrame:
    """只取指定标的的行 (谓词下推, 内存友好)。"""
    lf = pl.scan_parquet(str(enriched_dir / "date=*" / "part.parquet"))
    return (
        lf.select(SOURCE_COLUMNS)
        .filter(pl.col("symbol").is_in(symbols))
        .collect()
        .sort(["symbol", "date"])
    )


def compute_all(enriched_dir: Path) -> None:
    """分块算全部形态列, 按日期分区落到缓存目录。"""
    if CACHE.exists():
        shutil.rmtree(CACHE)
    CACHE.mkdir(parents=True, exist_ok=True)

    symbols = collect_symbols(enriched_dir)
    log(f"标的数: {len(symbols)}")

    t0 = time.time()
    for i in range(0, len(symbols), BLOCK_SIZE):
        chunk = symbols[i : i + BLOCK_SIZE]
        block = read_block(enriched_dir, chunk)
        if block.is_empty():
            continue
        patterns = compute_block(block)
        for key, part in patterns.partition_by("date", as_dict=True).items():
            # Polars 1.44 的 partition_by key 可能是标量或 tuple, 统一成 ISO 日期串
            day = key[0] if isinstance(key, tuple) else key
            day = str(day)
            target = CACHE / f"date={day}"
            target.mkdir(parents=True, exist_ok=True)
            part.write_parquet(target / "part.parquet", compression="zstd")
        done = min(i + BLOCK_SIZE, len(symbols))
        if (i // BLOCK_SIZE) % 5 == 0 or done == len(symbols):
            log(f"  计算 {done}/{len(symbols)} 标的, 用时 {time.time() - t0:.1f}s")


def write_back(enriched_dir: Path) -> int:
    """按 date 分区把形态列 join 回原分区。"""
    files = sorted(enriched_dir.glob("date=*/part.parquet"))
    t0 = time.time()
    written = 0
    for path in files:
        day = path.parent.name.removeprefix("date=")
        cache_path = CACHE / f"date={day}" / "part.parquet"
        target = pl.read_parquet(path)
        # 先丢掉已存在的形态列 (含历史遗留的 *_right 重复列) —— 否则 join 会产生重复列
        existing = [c for c in target.columns if c.startswith("pat_")]
        if existing:
            target = target.drop(existing)
        if cache_path.exists():
            add = pl.read_parquet(cache_path)
            target = target.join(add, on=["symbol", "date"], how="left")
        missing = [c for c in PATTERN_COLUMNS if c not in target.columns]
        if missing:
            target = target.with_columns([pl.lit(0.0, dtype=pl.Float32).alias(c) for c in missing])
        target = target.with_columns(
            [pl.col(c).cast(pl.Float32).fill_null(0.0).alias(c) for c in PATTERN_COLUMNS]
        )
        target.write_parquet(path, compression="zstd")
        written += 1
        if written % 500 == 0:
            log(f"  写回 {written}/{len(files)} 分区, 用时 {time.time() - t0:.1f}s")
    log(f"写回完成: {written} 个分区, 用时 {time.time() - t0:.1f}s")
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="kline_daily_enriched")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--skip-compute", action="store_true", help="复用已有缓存, 只做写回")
    args = parser.parse_args()
    enriched_dir = DATA / args.dir

    if not args.skip_compute:
        compute_all(enriched_dir)
    write_back(enriched_dir)

    if not args.keep_cache and CACHE.exists():
        shutil.rmtree(CACHE)
    log("完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

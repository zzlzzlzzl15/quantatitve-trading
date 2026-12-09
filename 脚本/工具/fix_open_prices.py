#!/usr/bin/env python3
"""修复日线 open 列的复权方向错误 (数据侧修复, 不改 TSP 上游)。

根因
----
脚本/工具/import_akshare_to_tsp.py::to_raw_prices 用
    factor = close / raw_close      # = 1 / 累积因子
    open  = open * factor           # ❌ 方向反了, 应为 open * 累积因子
把前复权开盘价还原成原始价, 于是 open 被多除了一次累积因子。
高分红老股 (累积因子 3~10) 的 open 缩小 10~100 倍:

    600998.SH 2023-06-28  kline_daily.open = 1.545   (正确 15.03)
                            high/low/close  = 正确
    全市场 1462 万行中 17.8 万行 (1.22%) 的 open 越出 [low, high] 区间,
    集中在 80 只长期高分红的老股上。

后果
----
- kline_daily.open 失真 → pipeline 按 raw×cum/total 复权 → enriched.open 同样失真
- open_t+1 撮合价错误 → 整手数与收益全部失真 (10 万小资金账户尤其致命)
- 形态列 (patterns.py 用 open 判「收阳」「日内涨幅」) 判定错误
- 任何以次日开盘价为基准的前视收益统计被污染

修复
----
CSV 源里 open 与 close 同源、同复权基准, 故

    new_open = close * (csv_open / csv_close)

分别套到两个口径 (close 是什么价, new_open 就是什么价):

    kline_daily*         close = 未复权原始价 → new_open = 原始开盘价
    kline_daily_enriched close = 前复权价     → new_open = 前复权开盘价

high / low / close / volume / amount / raw_* 一律不动 —— 它们本来就正确。

用法
----
    python 脚本/工具/fix_open_prices.py            # 全量修复
    python 脚本/工具/fix_open_prices.py --verify   # 只体检不修改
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
SRC = ROOT / "data" / "akshare_cn_1d"

MARKETS = {"sh": "SH", "sz": "SZ", "bj": "BJ"}

# (原始价目录, 前复权目录) —— 原始价目录的 close 未复权, 前复权目录的 close 已复权
TARGET_PAIRS = [
    ("kline_daily", "kline_daily_enriched"),
    ("kline_index_daily", "kline_index_enriched"),
]

CACHE = DATA / ".open_fix_cache"


def log(msg: str) -> None:
    print(msg, flush=True)


def classify(path: Path) -> tuple[str, str] | None:
    """文件名 → (symbol, kind); kind ∈ {stock, index}。"""
    stem = path.stem
    if len(stem) < 8:
        return None
    prefix = stem[:2]
    code = stem[2:]
    if prefix.lower() not in MARKETS or not code.isdigit() or len(code) != 6:
        return None
    symbol = f"{code}.{MARKETS[prefix.lower()]}"
    kind = "index" if prefix.isupper() else "stock"
    return symbol, kind


def read_csv_ratio(path: Path) -> tuple[str, str, pl.DataFrame] | None:
    """读单个 CSV 的 (symbol, kind, ratio=open/close)。"""
    info = classify(path)
    if info is None:
        return None
    symbol, kind = info
    try:
        df = pl.read_csv(
            path,
            schema_overrides={
                "date": pl.String,
                "open": pl.Float64,
                "close": pl.Float64,
            },
        )
    except Exception as exc:  # noqa: BLE001 - 单文件损坏不该中断整批
        log(f"跳过 {path.name}: {exc}")
        return None
    if df.is_empty():
        return None
    df = df.with_columns(
        pl.col("date").str.to_date("%Y-%m-%d", strict=False).alias("date"),
    )
    df = df.filter(
        pl.col("date").is_not_null()
        & pl.col("open").is_not_null()
        & pl.col("close").is_not_null()
        & (pl.col("close") > 0)
    )
    if df.is_empty():
        return None
    df = df.with_columns(
        pl.lit(symbol).alias("symbol"),
        pl.lit(kind).alias("kind"),
        (pl.col("open") / pl.col("close")).alias("ratio"),
    )
    return symbol, kind, df.select("symbol", "kind", "date", "ratio")


def build_ratio_cache(src: Path) -> int:
    """扫全部 CSV → 按 date 分区写 ratio 缓存。"""
    if CACHE.exists():
        shutil.rmtree(CACHE)
    CACHE.mkdir(parents=True, exist_ok=True)

    paths = sorted(src.glob("*.csv"))
    log(f"扫描 {len(paths)} 个 CSV ...")
    frames: list[pl.DataFrame] = []
    t0 = time.time()
    for path in paths:
        got = read_csv_ratio(path)
        if got is not None:
            frames.append(got[2])
    if not frames:
        raise SystemExit("没有可用的 CSV")
    big = pl.concat(frames, how="vertical_relaxed")
    del frames
    log(f"ratio 表: {big.height:,} 行, 用时 {time.time() - t0:.1f}s")

    t0 = time.time()
    groups = big.partition_by("date", maintain_order=True, as_dict=True, include_key=True)
    del big
    for key, part in groups.items():
        day = key[0]
        day_str = day.strftime("%Y-%m-%d") if hasattr(day, "strftime") else str(day)
        target = CACHE / f"date={day_str}"
        target.mkdir(parents=True, exist_ok=True)
        part.write_parquet(target / "part.parquet", compression="zstd")
    log(f"ratio 缓存: {len(groups)} 个日分区, 用时 {time.time() - t0:.1f}s")
    return len(groups)


def fix_partition(path: Path, ratio_path: Path, write: bool) -> tuple[int, int, list[dict]]:
    """修一个分区里的 open 列。返回 (总行数, 修复行数, 越界样例)。"""
    df = pl.read_parquet(path)
    total = df.height
    if total == 0:
        return 0, 0, []
    ratios = pl.read_parquet(ratio_path).select("symbol", "ratio")
    joined = df.join(ratios, on="symbol", how="left", maintain_order="left")
    new_open = joined["close"] * joined["ratio"]
    fixed = sum(1 for v in new_open if v is not None and v == v)
    joined = joined.with_columns(new_open.alias("open")).drop("ratio")

    bad = joined.filter(
        (pl.col("open") < pl.col("low") * 0.999)
        | (pl.col("open") > pl.col("high") * 1.001)
        | (pl.col("open") <= 0)
    )
    samples = bad.head(3).to_dicts() if bad.height else []
    if write:
        joined.write_parquet(path, compression="zstd")
    return total, fixed, samples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--verify", action="store_true", help="只体检不修改")
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    if not args.src.is_dir():
        raise SystemExit(f"源目录不存在: {args.src}")

    build_ratio_cache(args.src)

    t0 = time.time()
    grand_total = 0
    grand_fixed = 0
    all_samples: list[dict] = []
    for raw_dir, enriched_dir in TARGET_PAIRS:
        for name in (raw_dir, enriched_dir):
            base = DATA / name
            if not base.exists():
                continue
            files = sorted(base.glob("date=*/part.parquet"))
            total = 0
            fixed = 0
            for path in files:
                day = path.parent.name.removeprefix("date=")
                ratio_path = CACHE / f"date={day}" / "part.parquet"
                if not ratio_path.exists():
                    continue
                t, f, s = fix_partition(path, ratio_path, write=not args.verify)
                total += t
                fixed += f
                if s and len(all_samples) < 5:
                    all_samples.extend(s)
            log(f"{name}: {total:,} 行, 已修 {fixed:,} 行, 用时 {time.time() - t0:.1f}s")
            grand_total += total
            grand_fixed += fixed

    log("")
    log(f"合计 {grand_total:,} 行, 修复 {grand_fixed:,} 行")
    if all_samples:
        log("仍越界的样例 (需人工核查):")
        for row in all_samples:
            log(f"   {row}")
    else:
        log("open 越界: 0 行 ✓")

    if not args.keep_cache and CACHE.exists():
        shutil.rmtree(CACHE)
    return 0


if __name__ == "__main__":
    sys.exit(main())

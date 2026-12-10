#!/usr/bin/env python3
"""检查 qlib 的 `csi300` 成分表是否有**幸存者偏差**。

## 为什么必须查

S19 随机对照: qlib 随机 100 只 → 年化 +31.60%
本仓独立测算:  随机 100 只 (全历史含退市) → 年化 +8.87%

方向一致 (随机 > 指数), 但 **qlib 的数字高 3.5 倍**。
最可能的原因: **qlib 的 csi300 成分表只含"活到今天"的股票**。

## 怎么查

qlib 的 instruments 目录里存了成分股的历史变更记录。
对比:
  1. qlib 的 csi300 成分数 (按日期)
  2. 本仓"当时确实存在"的股票数 (全历史面板里当日有数据的)

如果 qlib 的成分表**只涨不减** (早期也是 300 只), 就是幸存者偏差。

## 输出

    reports/pattern_events/survivorship_check.json
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    # ── 1. qlib 的 instruments 目录 ──
    qlib_dir = Path.home() / ".qlib/qlib_data/cn_data_akshare/instruments"
    files = sorted(qlib_dir.glob("csi300*"))
    print(f"qlib instruments 里的 csi300 文件: {[f.name for f in files]}")

    # csi300.txt 是**当前**成分; csi300_YYYYMMDD.txt 是历史快照
    snaps = []
    for f in files:
        stem = f.stem
        if "_" in stem:
            snaps.append((stem.split("_")[-1], f))
    snaps.sort()
    print(f"历史快照数: {len(snaps)}")
    if snaps:
        print(f"  最早 {snaps[0][0]}  最新 {snaps[-1][0]}")
        for tag, f in snaps[:3] + snaps[-3:]:
            n = len([ln for ln in f.read_text().splitlines() if ln.strip()])
            print(f"    {tag}: {n} 只")

    # ── 2. 本仓当日实际存在的股票数 ──
    print("\n本仓面板: 每个日期实际有数据的股票数")
    import polars as pl
    counts = {}
    for p in sorted(glob.glob(str(ROOT / "external/tick-stock-panel/data/"
                                    "kline_daily_enriched/date=*/part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0[:4] not in ("2020", "2022", "2024", "2026"):
            continue
        part = pl.read_parquet(p, columns=["symbol"])
        counts[d0] = part.height
    for d in sorted(counts):
        print(f"  {d}: {counts[d]} 只")

    # ── 3. qlib 的 csi300 在各年的成分数 ──
    print("\nqlib csi300 各年成分数 (若早年也是 300 → 幸存者偏差):")
    by_year = {}
    for tag, f in snaps:
        y = tag[:4]
        if not tag.isdigit() or len(tag) != 8:
            continue
        n = len([ln for ln in f.read_text().splitlines() if ln.strip()])
        by_year.setdefault(y, []).append((tag, n))
    for y in sorted(by_year):
        vals = by_year[y]
        print(f"  {y}: {len(vals)} 个快照, 成分数 "
              f"{min(v for _, v in vals)}~{max(v for _, v in vals)}")

    out = {"qlib_snapshots": len(snaps),
           "qlib_by_year": {y: sorted(v) for y, v in by_year.items()},
           "our_market_counts": counts}
    (ROOT / "reports/pattern_events/survivorship_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print("\n已保存 reports/pattern_events/survivorship_check.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

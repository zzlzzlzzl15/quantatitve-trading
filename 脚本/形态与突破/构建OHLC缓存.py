"""构建**复权 OHLC 宽表**缓存 —— 价格行为突破检测器需要真实的高开低收。

## 为什么需要

`reports/stock_rotation/prepare_cache.pkl` 里**只有 close** (加 raw_high/raw_low),
没有复权的 open/high/low。而价格行为突破的判定完全依赖它们:

    突破成功 = 实体收在前高之上    → 需要 high[t-1] 与 close[t]
    突破失败 = 越过前高但收回      → 需要 high[t] 与 close[t] (上影线)

若用 close 冒充 high/low, 突破条件会退化成"收盘价涨了", 完全失去意义。

## 数据源

`external/tick-stock-panel/data/kline_daily_enriched/date=*/part.parquet`
    open / high / low / close  —— **已统一复权** (与 close 同一因子, 已验证)

## 输出

    reports/pattern_events/ohlc_wide.pkl
        {open, high, low, close}: DataFrame(index=date, columns=symbol)

## 用法

    .venv/bin/python 脚本/形态与突破/构建OHLC缓存.py
"""
from __future__ import annotations

import glob
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

PANEL = ROOT / "external/tick-stock-panel/data/kline_daily_enriched"
OUT = ROOT / "reports/pattern_events/ohlc_wide.pkl"
START = "2016-01-01"


def main() -> int:
    t0 = time.time()
    cols = ["symbol", "date", "open", "high", "low", "close"]
    frames = []
    files = sorted(glob.glob(str(PANEL / "date=*" / "part.parquet")))
    print(f"扫描 {len(files)} 个分区 ...", flush=True)
    for p in files:
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < START:
            continue
        part = pl.read_parquet(p, columns=cols)
        if not part.height:
            continue
        frames.append(part)
    print(f"  读入 {len(frames)} 个分区 ({time.time()-t0:.0f}s)", flush=True)

    df = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("date").cast(pl.Utf8).str.to_date())
    print(f"  {df.height} 行, {df['symbol'].n_unique()} 只", flush=True)

    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    out = {}
    for c in ("open", "high", "low", "close"):
        # 用 pandas pivot_table (aggfunc='first' 处理重复), 直接得到
        # index=date, columns=symbol 的宽表
        # ⚠️ 第一版用 polars pivot 再转置, 索引被搞成 1970 年的垃圾值
        w = pdf.pivot_table(index="date", columns="symbol", values=c,
                            aggfunc="first")
        w = w.apply(pd.to_numeric, errors="coerce").sort_index()
        out[c] = w
        print(f"  {c}: {w.shape}  {w.index[0].date()}~{w.index[-1].date()}",
              flush=True)

    # 校验: high >= low, 且 close 在 [low, high] 内
    h, l, c = out["high"], out["low"], out["close"]
    bad = ((h < l) | (c > h * 1.001) | (c < l * 0.999)).to_numpy().sum()
    print(f"\n校验 OHLC 自洽性: 异常 {bad} 个 "
          f"({bad/max(h.size,1):.4%})", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(out, f)
    print(f"已保存 {OUT} ({OUT.stat().st_size/1e6:.0f} MB, "
          f"{time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

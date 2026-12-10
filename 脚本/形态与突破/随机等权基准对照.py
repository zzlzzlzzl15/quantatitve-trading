#!/usr/bin/env python3
"""用**本仓数据**检验: 随机等权组合 vs 沪深300。

## 背景

S19 的随机对照 (qlib, 打分换成随机数) 跑出:
    组合年化 +31.60%  基准 -0.44%  **alpha +28.38%/年**

一个**随机**的 100 只 CSI300 成分股组合跑赢指数 28%/年 —— 逻辑上不可能。
三种可能:
  (A) qlib 的回测/记账有 bug
  (B) qlib 的 `csi300` 成分表**有幸存者偏差** (只含活到今天的股票)
  (C) A 股 2020-2026 里, 某类股票确实暴涨, 随机组合恰好沾到

## 本脚本

用**本仓数据** (含退市股的全历史面板) 独立复现:
  1. 随机选 100 只, 等权, 月度调仓 → 年化
  2. 全市场等权 (含退市) → 年化
  3. 与沪深300 对比

⚠️ **不用 pivot** —— 全历史面板 pivot 会把索引搞坏 (NaT)。
改成**逐日累加**的方式: 维护一个 `symbol -> 当日收益` 的 dict。

## 输出

    reports/pattern_events/random_100_check.json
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

TRADING_DAYS = 244


def iter_daily(start: str):
    """逐日产出 (date, {symbol: close})。"""
    import polars as pl
    for p in sorted(glob.glob(str(ROOT / "external/tick-stock-panel/data/"
                                    "kline_daily_enriched/date=*/part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < start:
            continue
        part = pl.read_parquet(p, columns=["symbol", "date", "close"])
        if not part.height:
            continue
        part = part.with_columns(pl.col("date").cast(pl.Utf8).str.to_date(),
                               pl.col("close").cast(pl.Utf8, strict=False)
                               .str.replace("--", None)
                               .cast(pl.Float64, strict=False))
        d = part["date"][0]
        yield d, dict(zip(part["symbol"].to_list(),
                          part["close"].to_list()))


def main() -> int:
    print("逐日扫描全历史面板 ...", flush=True)
    dates: list = []
    rows: list[dict] = []
    for d, m in iter_daily("2020-01-02"):
        dates.append(d)
        rows.append(m)
    print(f"  {len(dates)} 个交易日 ({dates[0]} ~ {dates[-1]})")

    # 基准
    idx = pd.read_csv(ROOT / "data/akshare_cn_1d/SH000300.csv",
                      usecols=["date", "close"])
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.set_index("date")["close"]
    bench_close = idx.reindex(pd.DatetimeIndex(dates)).ffill().to_numpy()
    bench = np.zeros(len(dates))
    bench[1:] = bench_close[1:] / bench_close[:-1] - 1.0
    bm_cagr = np.prod(1 + bench) ** (TRADING_DAYS / len(bench)) - 1
    print(f"  沪深300 年化 {bm_cagr:+.2%}")

    # ── 随机 100 只等权 (月度调仓) ──
    print("\n=== 随机 100 只等权组合 (月度调仓, 多次抽样) ===")
    rng = np.random.default_rng(20241209)
    keys = [f"{d.year}-{d.month}" for d in dates]
    reb = np.array([k != prev for k, prev in
                    zip(keys, [None] + keys[:-1])])
    trials = 100
    cagrs = []
    for _ in range(trials):
        hold: set[str] = set()
        daily = np.zeros(len(dates))
        for i in range(len(dates)):
            if reb[i]:
                avail = [s for s, v in rows[i].items()
                         if v is not None and v > 0]
                if len(avail) >= 100:
                    hold = set(rng.choice(avail, 100, replace=False))
            if hold and i > 0:
                # 用当日/前一日价格算持仓收益
                tot = 0.0
                cnt = 0
                for s in hold:
                    p0 = rows[i - 1].get(s)
                    p1 = rows[i].get(s)
                    if p0 and p1 and p0 > 0:
                        tot += p1 / p0 - 1.0
                        cnt += 1
                if cnt:
                    daily[i] = tot / cnt
        cagrs.append(np.prod(1 + daily) ** (TRADING_DAYS / len(daily)) - 1)
    cagrs = np.array(cagrs)
    print(f"  年化: 均值 {cagrs.mean():+.2%}  中位 {np.median(cagrs):+.2%}  "
          f"P5 {np.percentile(cagrs,5):+.2%}  P95 {np.percentile(cagrs,95):+.2%}")
    print(f"  跑赢沪深300 的比例: {(cagrs > bm_cagr).mean():.0%}")

    # ── 全市场等权 (含退市) ──
    print("\n=== 全市场等权 (含退市) ===")
    daily_all = np.zeros(len(dates))
    for i in range(1, len(dates)):
        tot, cnt = 0.0, 0
        for s, p1 in rows[i].items():
            p0 = rows[i - 1].get(s)
            if p0 and p1 and p0 > 0:
                tot += p1 / p0 - 1.0
                cnt += 1
        if cnt:
            daily_all[i] = tot / cnt
    all_cagr = np.prod(1 + daily_all) ** (TRADING_DAYS / len(daily_all)) - 1
    print(f"  年化 {all_cagr:+.2%}  波动 {daily_all.std(ddof=1)*np.sqrt(TRADING_DAYS):.2%}")

    out = {
        "random_100": {"mean": float(cagrs.mean()),
                        "median": float(np.median(cagrs)),
                        "p5": float(np.percentile(cagrs, 5)),
                        "p95": float(np.percentile(cagrs, 95)),
                        "pct_above_bench": float((cagrs > bm_cagr).mean())},
        "bench_cagr": float(bm_cagr),
        "all_equity_cagr": float(all_cagr),
        "all_equity_vol": float(daily_all.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "period": f"{dates[0]} ~ {dates[-1]}",
    }
    (ROOT / "reports/pattern_events/random_100_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n已保存 reports/pattern_events/random_100_check.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

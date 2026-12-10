#!/usr/bin/env python3
"""用**本仓数据**直接检验: 随机选 100 只 CSI300 成分股, 能不能跑赢指数?

## 为什么必须独立验证

S19 的随机对照 (qlib, 打分换成随机数) 跑出:
    组合年化 +31.60%  基准 -0.44%  **alpha +28.38%/年**

一个**随机**的 100 只 CSI300 成分股组合跑赢指数 28%/年 —— 这在逻辑上不可能。
三种可能:
  (A) qlib 的回测/记账有 bug
  (B) qlib 的 `csi300` 成分表**有幸存者偏差** (只含活到今天的股票)
  (C) A 股 2020-2026 里, 某类股票确实暴涨, 而随机组合恰好沾到

本脚本用**本仓数据** (含退市股的全历史面板) 独立复现:
  1. 随机选股 (等权) 的年化
  2. 与沪深300对比
  3. 看 2020-2026 沪深300 成分股的"事后涨幅"分布 —— 若整体暴涨, 说明 (C) 有可能

## 数据

    external/tick-stock-panel/data/kline_daily_enriched/   (全历史含退市)
    data/akshare_cn_1d/SH000300.csv                        (基准)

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
FEE = 0.0013


def load_wide(start: str = "2020-01-02"):
    """全历史面板 → (日期, 股票) 的收盘价宽表。"""
    import polars as pl
    frames = []
    for p in sorted(glob.glob(str(ROOT / "external/tick-stock-panel/data/"
                                    "kline_daily_enriched/date=*/part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < start:
            continue
        part = pl.read_parquet(p, columns=["symbol", "date", "close"])
        if part.height:
            frames.append(part)
    df = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("date").cast(pl.Utf8).str.to_date())
    # ⚠️ 部分分区的 close 是字符串 (数据里混了 "--" 之类的占位) → 强制转数值
    df = df.with_columns(
        pl.col("close").cast(pl.Utf8, strict=False)
        .str.replace("--", None)
        .cast(pl.Float64, strict=False))
    out = df.pivot(on="date", index="symbol", values="close").to_pandas()
    out.index = pd.to_datetime(out.index)
    out = out.apply(pd.to_numeric, errors="coerce")
    return out.sort_index()


def main() -> int:
    print("加载全历史面板 ...", flush=True)
    px = load_wide()
    print(f"  {px.shape[0]} 个交易日, {px.shape[1]} 只股票", flush=True)

    idx = pd.read_csv(ROOT / "data/akshare_cn_1d/SH000300.csv",
                      usecols=["date", "close"])
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.set_index("date")["close"].reindex(px.index).ffill()
    idx = pd.to_numeric(idx, errors="coerce").fillna(0.0)
    bench = idx.pct_change().fillna(0.0).to_numpy()

    ret = px.pct_change().fillna(0.0)
    n = len(px)

    # ── 随机 100 只等权组合 (月度调仓) ──
    print("\n=== 随机 100 只等权组合 (月度调仓) vs 沪深300 ===")
    rng = np.random.default_rng(20241209)
    trials = 200
    cagrs = []
    for t in range(trials):
        keys = pd.Series([f"{d.year}-{d.month}" for d in px.index])
        reb = (~keys.duplicated()).to_numpy()
        hold: list[str] = []
        daily = np.zeros(n)
        for i in range(n):
            if reb[i]:
                avail = px.columns[px.iloc[i].notna()].tolist()
                if len(avail) >= 100:
                    hold = list(rng.choice(avail, 100, replace=False))
            if hold:
                r = ret.iloc[i]
                daily[i] = float(np.nanmean(r[hold].to_numpy()))
        cagrs.append(np.prod(1 + daily) ** (TRADING_DAYS / n) - 1)
    cagrs = np.array(cagrs)
    bm = np.prod(1 + bench) ** (TRADING_DAYS / n) - 1
    print(f"  随机组合年化: 均值 {cagrs.mean():+.2%}  中位 {np.median(cagrs):+.2%}  "
          f"P5 {np.percentile(cagrs,5):+.2%}  P95 {np.percentile(cagrs,95):+.2%}")
    print(f"  沪深300 年化: {bm:+.2%}")
    print(f"  随机组合跑赢基准的比例: {(cagrs > bm).mean():.0%}")
    print(f"  → 若这个比例接近 100%, 说明**等权随机组合本身就碾压指数**")
    print(f"    (A 股小盘/等权效应), 那么 qlib 那个 +31% 就不奇怪 ——")
    print(f"    但也说明 qlib 那个数字**不能当作 alpha**。")

    # ── 沪深300 成分股 (qlib 的 universe) 的整体表现 ──
    print("\n=== 本仓口径: 沪深300 成分股的等权表现 ===")
    # 用 akshare 的沪深300 成分 (当前快照) —— qlib 用的就是快照
    try:
        import akshare as ak
        cons = ak.index_stock_cons_csindex(symbol="000300")
        codes = set(cons["成分券代码"].astype(str).str.zfill(6) + ".SZ")
        # SH 的要单独处理
        codes |= {c + ".SH" for c in cons["成分券代码"].astype(str).str.zfill(6)}
        avail = [c for c in px.columns if c[:6] in
                 {x[:6] for x in codes}]
        print(f"  快照成分 {len(codes)} 只, 本仓面板里匹配 {len(avail)} 只")
        if avail:
            daily = ret[avail].mean(axis=1).fillna(0.0).to_numpy()
            print(f"  等权年化 {np.prod(1+daily)**(TRADING_DAYS/n)-1:+.2%}  "
                  f"波动 {daily.std(ddof=1)*np.sqrt(TRADING_DAYS):.2%}")
            print(f"  vs 沪深300 {bm:+.2%}")
            print(f"  → 差 {(np.prod(1+daily)**(TRADING_DAYS/n)-1) - bm:+.2%}/年")
    except Exception as e:  # noqa: BLE001
        print(f"  取成分失败: {type(e).__name__}: {e}")

    # ── 全部股票等权 (含退市) ──
    daily_all = ret.mean(axis=1).fillna(0.0).to_numpy()
    print(f"\n=== 全市场等权 (含退市) ===")
    print(f"  年化 {np.prod(1+daily_all)**(TRADING_DAYS/n)-1:+.2%}  "
          f"波动 {daily_all.std(ddof=1)*np.sqrt(TRADING_DAYS):.2%}")
    print(f"  vs 沪深300 {bm:+.2%}")

    out = {
        "random_100": {"mean": float(cagrs.mean()),
                        "median": float(np.median(cagrs)),
                        "p5": float(np.percentile(cagrs, 5)),
                        "p95": float(np.percentile(cagrs, 95)),
                        "pct_above_bench": float((cagrs > bm).mean())},
        "bench_cagr": float(bm),
        "all_equity_cagr": float(np.prod(1 + daily_all) ** (TRADING_DAYS / n) - 1),
        "period": f"{px.index[0].date()} ~ {px.index[-1].date()}",
    }
    (ROOT / "reports/pattern_events/random_100_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n已保存 reports/pattern_events/random_100_check.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

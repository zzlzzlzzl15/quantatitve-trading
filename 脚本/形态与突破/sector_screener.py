"""板块筛选器 —— 第 2 层: 用验证过的形态信号 + 板块强度给板块打分。

打分卡口径 (全部来自实测, 不靠经验):
  1. **形态信号** (脚本/形态与突破/signal_scorecard.py):
       - (三尊底, major)  +40 分   ← 唯一稳健正向的底部信号 (ex20 +1.18%, t=+5.82)
       - (杯状带柄, minor) +25 分   ← 样本少, 权重低
       - (双顶/三重顶, grand) 与 (倒头肩, major) → **硬过滤, 直接剔除**
  2. **板块强度**: 近20/60日相对全市场排名 (分位越高越好)
  3. **量能结构**: 近5日量能 / 近60日量能 (放量启动)
  4. **位置**: 距60日高点的距离 (接近高点=突破在即)

用法:
  .venv/bin/python -m quantlab.patterns.sector_screener --date 2026-12-01 --top 10
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.signal_scorecard import (  # noqa: E402
    AVOID_SIGNALS, VALID_BUY_SIGNALS,
)

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
BREAKOUTS = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
CATALOG = ROOT / "data" / "sector_index" / "catalog.parquet"


def load_sector_features(day: date, lookback: int = 260) -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET).rename({"thscode": "symbol"}).with_columns(
        pl.col("date").cast(pl.Utf8).str.to_date())
    df = df.filter(pl.col("date") <= day).sort(["symbol", "date"])
    df = df.with_columns(pl.int_range(pl.len()).over("symbol").alias("_i"))
    df = df.filter(pl.col("_i") >= pl.col("_i").max().over("symbol") - lookback).drop("_i")
    f = df.with_columns([
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        pl.col("high").rolling_max(60).over("symbol").alias("hh60"),
        pl.col("close").pct_change(20).over("symbol").alias("mom20"),
        pl.col("close").pct_change(60).over("symbol").alias("mom60"),
        pl.col("volume").rolling_mean(5).over("symbol").alias("vma5"),
        pl.col("volume").rolling_mean(60).over("symbol").alias("vma60"),
    ])
    last = f.group_by("symbol").last()
    return last.drop_nulls(["close", "ma20", "ma60", "hh60", "mom20", "mom60", "vma5", "vma60"])


def score_sectors(day: date, top: int) -> pl.DataFrame:
    feat = load_sector_features(day)
    if feat.is_empty():
        return feat

    # 全市场基准动量 (用于相对强度)
    mkt20 = feat["mom20"].mean() or 0.0
    mkt60 = feat["mom60"].mean() or 0.0

    # 形态事件 (最近 10 天内的突破)
    events = pl.DataFrame()
    if BREAKOUTS.exists():
        ev = pl.read_parquet(BREAKOUTS).with_columns(
            pl.col("breakout_date").cast(pl.Date))
        ev = ev.filter(pl.col("breakout_date") <= day)
        if ev.height:
            cutoff = day - __import__("datetime").timedelta(days=10)
            events = ev.filter(pl.col("breakout_date") >= cutoff)

    rows = []
    for r in feat.iter_rows(named=True):
        sym = r["symbol"]
        ev_rows = events.filter(pl.col("symbol") == sym) if not events.is_empty() else None
        pattern_bonus = 0.0
        avoid = False
        pats = []
        if ev_rows is not None and ev_rows.height:
            for e in ev_rows.iter_rows(named=True):
                key = (e["pattern"], e["scale"])
                pats.append(f"{e['pattern']}/{e['scale']}")
                if key in AVOID_SIGNALS:
                    avoid = True
                elif key in VALID_BUY_SIGNALS:
                    pattern_bonus = max(pattern_bonus, VALID_BUY_SIGNALS[key])
        if avoid:
            continue    # 硬过滤: 顶部形态 → 直接剔除

        # 相对强度分 (0~30): 近20日相对全市场
        rel20 = (r["mom20"] or 0) - mkt20
        s_strength = max(0.0, min(30.0, (rel20 + 0.05) / 0.15 * 30.0))
        # 量能分 (0~20): 放量启动
        vol_ratio = r["vma5"] / r["vma60"] if r["vma60"] else 1.0
        s_volume = max(0.0, min(20.0, (vol_ratio - 0.9) / 0.8 * 20.0))
        # 位置分 (0~20): 接近60日高点
        near_high = 1 - (r["hh60"] - r["close"]) / r["hh60"] if r["hh60"] else 0
        s_position = max(0.0, min(20.0, near_high / 0.08 * 20.0))
        # 趋势分 (0~20): 站上均线
        s_trend = 10.0 if r["close"] > r["ma20"] else 0.0
        s_trend += 10.0 if r["ma20"] > r["ma60"] else 0.0

        rows.append({
            "symbol": sym, "name": r["name"], "tag": r["tag"],
            "score": round(pattern_bonus + s_strength + s_volume + s_position + s_trend, 1),
            "pattern_bonus": pattern_bonus,
            "patterns": ",".join(sorted(set(pats))),
            "rel_mom20": round(rel20, 4),
            "mom20": round(r["mom20"] or 0, 4),
            "vol_ratio5_60": round(vol_ratio, 3),
            "near_high60": round(near_high, 4),
        })
    return pl.DataFrame(rows).sort("score", descending=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pl.read_parquet(SECTOR_PARQUET)
    day = date.fromisoformat(args.date) if args.date else df["date"].max()
    res = score_sectors(day, args.top)
    if res.is_empty():
        print("无候选板块")
        return
    pl.Config.set_tbl_rows(30)
    print(f"=== 板块筛选 {day} (Top {args.top}) ===")
    print(res.head(args.top).select(
        ["name", "symbol", "score", "pattern_bonus", "rel_mom20",
         "vol_ratio5_60", "near_high60", "patterns"]))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        res.write_parquet(out)
        print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

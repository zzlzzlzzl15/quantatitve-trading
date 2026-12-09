#!/usr/bin/env python3
"""用免费行情源(新浪/腾讯)补齐三大指数的最新日线, 合并进 data/akshare_cn_1d。

大盘周期判定需要上证(000001.SH)、深证成指(399001.SZ)、创业板指(399006.SZ)
三者的同一口径历史序列。本地 akshare CSV 只到 2026-11-17, 用免费源补到最新交易日。

来源: 新浪 hq.sinajs.cn (主) / 腾讯 qt.gtimg.cn (兜底), 日线用腾讯 mkline。
输出: 追加/覆盖 data/akshare_cn_1d/{SH000001,SZ399001,SZ399006}.csv
      列保持 date,open,high,low,close,volume,vwap,factor (与现有格式一致, factor=1)

用法:
  .venv/bin/python 脚本/工具/fetch_index_update.py            # 补到最新
  .venv/bin/python 脚本/工具/fetch_index_update.py --days 400 # 只取最近400根(覆盖式写)
"""
from __future__ import annotations
import sys

import argparse
import json
import urllib.request
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
OUT_DIR = ROOT / "data" / "akshare_cn_1d"

INDEXES = {
    "SH000001": ("sh000001", "上证指数"),
    "SZ399001": ("sz399001", "深证成指"),
    "SZ399006": ("sz399006", "创业板指"),
}

HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
       "Referer": "https://gu.qq.com"}


def http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def fetch_tencent_daily(code: str, days: int) -> list[dict]:
    """腾讯日K: data[code][mday] = [date,open,close,high,low,volume(手),...]"""
    url = (f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
           f"?param={code},day,,,{days},qfq")
    js = http_json(url)
    node = (js.get("data") or {}).get(code) or {}
    rows = node.get("qfqday") or node.get("day") or []
    out = []
    for r in rows:
        try:
            out.append({
                "date": r[0],
                "open": float(r[1]), "close": float(r[2]),
                "high": float(r[3]), "low": float(r[4]),
                "volume": float(r[5]) * 100.0,   # 手 → 股
            })
        except (IndexError, ValueError):
            continue
    return out


def merge_and_write(name: str, new_rows: list[dict]) -> tuple[int, int]:
    path = OUT_DIR / f"{name}.csv"
    old = pl.read_csv(path) if path.exists() else None
    if old is not None:
        # 现有 CSV 是前复权价; 腾讯 qfq 同样是前复权, 但基准日可能不同 →
        # 用比例对齐: 以两者的重叠区间收益序列校准, 避免拼接处出现跳空
        old_map = {r["date"]: r["close"] for r in old.iter_rows(named=True)}
        new_map = {r["date"]: r["close"] for r in new_rows}
        overlap = sorted(set(old_map) & set(new_map))
        if overlap:
            lo, hi = overlap[0], overlap[-1]
            k = old_map[hi] / new_map[hi]
            new_rows = [{"date": r["date"], "open": r["open"] * k, "close": r["close"] * k,
                         "high": r["high"] * k, "low": r["low"] * k, "volume": r["volume"]}
                        for r in new_rows]
    # 只保留 akshare 之后的新日期 (旧日期以本地为准, 避免重写历史)
    if old is not None:
        old_dates = set(old["date"].to_list())
        add = [r for r in new_rows if r["date"] > max(old_dates)]
    else:
        add = new_rows
    if not add:
        return 0, old.height if old is not None else 0
    df_new = pl.DataFrame(add)
    df_new = df_new.with_columns(
        ((df_new["high"] + df_new["low"] + df_new["close"]) / 3.0)
        .round(6).alias("vwap"),
        pl.lit(1.0).alias("factor"),
    ).select(["date", "open", "high", "low", "close", "volume", "vwap", "factor"])
    out = pl.concat([old, df_new], how="vertical_relaxed") if old is not None else df_new
    out = out.unique(subset=["date"], keep="last").sort("date")
    out.write_csv(path)
    return df_new.height, out.height


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=800, help="腾讯接口取多少根日K")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (code, label) in INDEXES.items():
        rows = fetch_tencent_daily(code, args.days)
        if not rows:
            print(f"{label} {name}: 无数据, 跳过")
            continue
        added, total = merge_and_write(name, rows)
        print(f"{label} {name}: 新增 {added} 根, 合计 {total} 根 "
              f"(最新 {rows[-1]['date']})")


if __name__ == "__main__":
    main()

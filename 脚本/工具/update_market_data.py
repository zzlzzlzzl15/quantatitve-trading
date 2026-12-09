#!/usr/bin/env python3
"""每日增量更新: 三大指数 + 同花顺板块指数日线 → 本地 CSV / parquet。

用于给大盘状态机与板块打分卡提供**最新**数据:
  - 三大指数 (上证/深证/创业板): data/akshare_cn_1d/{SH000001,SZ399001,SZ399006}.csv
    来源: 腾讯日K (免费), 与既有 akshare 前复权序列对齐 (按重叠区间比例校准)
  - 板块指数: data/sector_index/daily.parquet
    来源: fuyao 同花顺板块历史K (近5年)

用法:
  .venv/bin/python 脚本/工具/update_market_data.py            # 全部
  .venv/bin/python 脚本/工具/update_market_data.py --index-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
IDX_DIR = ROOT / "data" / "akshare_cn_1d"
SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
SH = timezone(timedelta(hours=8))

INDEXES = {
    "SH000001": ("sh000001", "上证指数"),
    "SZ399001": ("sz399001", "深证成指"),
    "SZ399006": ("sz399006", "创业板指"),
}
TENCENT_HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
                "Referer": "https://gu.qq.com"}


def http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=TENCENT_HDR)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def fetch_tencent_daily(code: str, days: int = 400) -> list[dict]:
    """腾讯日K: 返回 [{date, open, close, high, low, volume(股)}]"""
    url = (f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
           f"?param={code},day,,,{days},qfq")
    js = http_json(url)
    node = (js.get("data") or {}).get(code) or {}
    rows = node.get("qfqday") or node.get("day") or []
    out = []
    for r in rows:
        try:
            out.append({
                "date": r[0], "open": float(r[1]), "close": float(r[2]),
                "high": float(r[3]), "low": float(r[4]),
                "volume": float(r[5]) * 100.0,
            })
        except (IndexError, ValueError):
            continue
    return out


def update_index(code: str, label: str, tcode: str | None = None) -> int:
    """更新单个指数的日K CSV。

    ⚠️ `tcode` 是腾讯接口用的**小写**代码 (sh000001), 必须传。
    腾讯接口对大小写敏感: 传大写 SH000001 会返回空节点 → 静默"无数据"。
    这个 bug 让指数日K 从 2026-11-05 起就再没更新过, 并进而
    阻塞了 `/api/kline/daily` (日K完整性状态依赖指数定版)。
    """
    path = IDX_DIR / f"{code}.csv"
    old = pl.read_csv(path) if path.exists() else None
    new_rows = fetch_tencent_daily(tcode or code)
    if not new_rows:
        print(f"  {label}: 无数据 (tcode={tcode or code!r})")
        return 0
    if old is not None:
        old_map = {r["date"]: r["close"] for r in old.iter_rows(named=True)}
        new_map = {r["date"]: r["close"] for r in new_rows}
        overlap = sorted(set(old_map) & set(new_map))
        if overlap:
            # 用重叠区间的最后一个点校准比例 (腾讯 qfq 与本地 akshare 前复权基准可能不同)
            hi = overlap[-1]
            k = old_map[hi] / new_map[hi]
            new_rows = [{**r, "open": r["open"] * k, "close": r["close"] * k,
                         "high": r["high"] * k, "low": r["low"] * k} for r in new_rows]
        old_dates = set(old["date"].to_list())
        add = [r for r in new_rows if r["date"] > max(old_dates)]
    else:
        add = new_rows
    if not add:
        print(f"  {label}: 已是最新 ({old['date'].max() if old is not None else '-'})")
        return 0
    df_new = pl.DataFrame(add).with_columns(
        ((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0)
        .round(6).alias("vwap"),
        pl.lit(1.0).alias("factor"))
    out = pl.concat([old, df_new.select(old.columns)], how="vertical_relaxed") \
        if old is not None else df_new
    out = out.unique(subset=["date"], keep="last").sort("date")
    out.write_csv(path)
    print(f"  {label}: 新增 {df_new.height} 根 → {out['date'].max()}")
    return df_new.height


def get_fuyao_key() -> str:
    key = os.getenv("FUYAO_API_KEY", "").strip()
    if key:
        return key
    for p in [ROOT / "external" / "tick-stock-panel" / "data" / "user_data" / "secrets.json",
              ROOT / "external" / "tick-stock-panel" / "data" / "secrets.json"]:
        if p.exists():
            k = json.loads(p.read_text(encoding="utf-8")).get("fuyao_api_key")
            if k:
                return k.strip()
    raise SystemExit("未找到 FUYAO_API_KEY")


def update_sectors() -> int:
    """板块指数增量: 用 fuyao 批量历史K 覆盖最近窗口 (接口只支持近5年, 直接全量重拉)。"""
    key = get_fuyao_key()
    cat = pl.read_parquet(ROOT / "data" / "sector_index" / "catalog.parquet")
    now = datetime.now(tz=SH)
    start = (now - timedelta(days=365 * 5)).replace(hour=0, minute=0, second=0, microsecond=0)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(now.replace(hour=23, minute=59, second=59).timestamp() * 1000)

    codes = cat["thscode"].to_list()
    rows = []
    batches = [codes[i:i + 10] for i in range(0, len(codes), 10)]
    for i, b in enumerate(batches):
        url = (f"https://fuyao.aicubes.cn/api/a-share-index/prices/historical-batch?"
               + urllib.parse.urlencode({
                   "thscodes": ",".join(b), "interval": "1d",
                   "start": start_ms, "end": end_ms}))
        try:
            req = urllib.request.Request(
                url, headers={"X-api-key": key, "User-Agent": "sector-upd/1.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                data = json.loads(r.read())
            if data.get("code") != 0:
                continue
            for grp in (data.get("data") or {}).get("item") or []:
                c = grp.get("thscode")
                for bar in grp.get("item") or []:
                    rows.append({
                        "thscode": c,
                        "date": datetime.fromtimestamp(bar["date_ms"] / 1000, tz=SH).date(),
                        "open": bar.get("open_price"), "high": bar.get("high_price"),
                        "low": bar.get("low_price"), "close": bar.get("close_price"),
                        "volume": bar.get("volume"), "amount": bar.get("turnover"),
                    })
        except Exception:  # noqa: BLE001
            pass
        if (i + 1) % 20 == 0:
            print(f"  板块 {i+1}/{len(batches)} 批, {len(rows)} 行", flush=True)
    if not rows:
        print("  板块: 无数据")
        return 0
    df = pl.DataFrame(rows)
    name_map = {r["thscode"]: r["name"] for r in cat.iter_rows(named=True)}
    tag_map = {r["thscode"]: r["tag"] for r in cat.iter_rows(named=True)}
    df = df.with_columns([
        pl.col("thscode").replace_strict(name_map, default="").alias("name"),
        pl.col("thscode").replace_strict(tag_map, default="").alias("tag"),
    ]).unique(subset=["thscode", "date"], keep="last").sort(["thscode", "date"])
    df.write_parquet(SECTOR_PARQUET)
    print(f"  板块: {df.height} 行, {df['thscode'].n_unique()} 个, 最新 {df['date'].max()}")
    return df.height


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--sector-only", action="store_true")
    args = ap.parse_args()

    if not args.sector_only:
        print("更新三大指数:")
        for code, (tcode, label) in INDEXES.items():
            update_index(code, label, tcode)
    if not args.index_only:
        print("更新板块指数:")
        update_sectors()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""采集同花顺板块指数日线 (概念 + 行业) → 本地 parquet, 供板块级形态识别使用。

数据源: fuyao (同花顺官方) 指数历史 K 线
  GET /api/a-share-index/catalog/ths-index-list?tag=cn_concept|industry
  GET /api/a-share-index/prices/historical-batch   (批量, 单次最多 10 个代码)

接口限制: **仅支持近 5 个自然年** (下界=查询日往前5年零点)。这对形态识别足够:
形态窗口最长 250 个交易日, 5 年 ≈ 1200 根日线。

输出:
  data/sector_index/daily.parquet   列: thscode, name, tag, date, open, high, low, close, volume, amount
  data/sector_index/catalog.parquet 列: thscode, name, tag

用法:
  .venv/bin/python 脚本/工具/fetch_sector_index.py                    # 概念+行业
  .venv/bin/python 脚本/工具/fetch_sector_index.py --tag industry
  .venv/bin/python 脚本/工具/fetch_sector_index.py --limit 20         # 试跑
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
OUT_DIR = ROOT / "data" / "sector_index"
SH = timezone(timedelta(hours=8))
API = "https://fuyao.aicubes.cn"

# fuyao key: 优先环境变量, 其次面板 secrets.json
def get_key() -> str:
    key = os.getenv("FUYAO_API_KEY", "")
    if key:
        return key.strip()
    # 面板 secrets.json
    for p in [
        ROOT / "external" / "tick-stock-panel" / "data" / "user_data" / "secrets.json",
        ROOT / "external" / "tick-stock-panel" / "data" / "secrets.json",
    ]:
        if p.exists():
            try:
                k = json.loads(p.read_text(encoding="utf-8")).get("fuyao_api_key")
                if k:
                    return k.strip()
            except Exception:  # noqa: BLE001
                pass
    raise SystemExit("未找到 FUYAO_API_KEY (环境变量或面板 secrets.json)")


KEY = get_key()


def api_get(path: str, params: dict, retries: int = 3) -> dict:
    url = f"{API}{path}?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, headers={"X-api-key": KEY, "User-Agent": "sector-idx/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                payload = json.loads(r.read())
            code = payload.get("code")
            if code == 0:
                return payload.get("data") or {}
            # 限频/业务错误: 退避重试
            last = f"code={code} msg={payload.get('message')}"
            time.sleep(1.5 * (attempt + 1))
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{path} 失败: {last}")


def fetch_catalog(tag: str) -> list[dict]:
    data = api_get("/api/a-share-index/catalog/ths-index-list", {"tag": tag})
    items = data.get("item") or []
    return [{"thscode": x.get("thscode"), "name": x.get("name"), "tag": tag}
            for x in items if x.get("thscode")]


def fetch_batch(codes: list[str], start_ms: int, end_ms: int) -> list[dict]:
    """批量取板块指数日线 (单次最多 10 个代码)。"""
    data = api_get("/api/a-share-index/prices/historical-batch", {
        "thscodes": ",".join(codes), "interval": "1d",
        "start": start_ms, "end": end_ms,
    })
    out = []
    for grp in data.get("item") or []:
        code = grp.get("thscode")
        for bar in grp.get("item") or []:
            out.append({
                "thscode": code,
                "date": datetime.fromtimestamp(bar["date_ms"] / 1000, tz=SH).date(),
                "open": bar.get("open_price"), "high": bar.get("high_price"),
                "low": bar.get("low_price"), "close": bar.get("close_price"),
                "volume": bar.get("volume"), "amount": bar.get("turnover"),
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="all", choices=["all", "cn_concept", "industry"])
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 个板块 (调试)")
    ap.add_argument("--years", type=int, default=5, help="历史年数 (接口上限5)")
    args = ap.parse_args()

    tags = ["cn_concept", "industry"] if args.tag == "all" else [args.tag]
    cat_rows = []
    for t in tags:
        items = fetch_catalog(t)
        print(f"{t}: {len(items)} 个板块", flush=True)
        cat_rows.extend(items)
    if args.limit:
        cat_rows = cat_rows[:args.limit]

    now = datetime.now(tz=SH)
    # 接口下界=查询日往前5年零点; 上界=今天
    start = (now - timedelta(days=365 * args.years)).replace(
        hour=0, minute=0, second=0, microsecond=0)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(now.replace(hour=23, minute=59, second=59).timestamp() * 1000)
    print(f"区间: {start.date()} ~ {now.date()}", flush=True)

    codes = [r["thscode"] for r in cat_rows]
    rows = []
    batches = [codes[i:i + 10] for i in range(0, len(codes), 10)]
    t0 = time.time()
    for i, b in enumerate(batches):
        try:
            rows.extend(fetch_batch(b, start_ms, end_ms))
        except Exception as e:  # noqa: BLE001
            print(f"  批 {i+1}/{len(batches)} 失败: {e}", flush=True)
        if (i + 1) % 10 == 0 or i == len(batches) - 1:
            print(f"  {i+1}/{len(batches)} 批, 已取 {len(rows)} 行, "
                  f"{time.time()-t0:.0f}s", flush=True)
        time.sleep(0.12)

    if not rows:
        print("无数据")
        return
    df = pl.DataFrame(rows)
    name_map = {r["thscode"]: r["name"] for r in cat_rows}
    tag_map = {r["thscode"]: r["tag"] for r in cat_rows}
    df = df.with_columns([
        pl.col("thscode").replace_strict(name_map, default="").alias("name"),
        pl.col("thscode").replace_strict(tag_map, default="").alias("tag"),
    ])
    df = df.unique(subset=["thscode", "date"], keep="last").sort(["thscode", "date"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT_DIR / "daily.parquet")
    pl.DataFrame(cat_rows).write_parquet(OUT_DIR / "catalog.parquet")
    print(f"\n落盘 {df.height} 行, {df['thscode'].n_unique()} 个板块 → {OUT_DIR}")
    print(df.group_by("tag").agg([
        pl.len().alias("行数"),
        pl.col("thscode").n_unique().alias("板块数"),
        pl.col("date").min().alias("起"),
        pl.col("date").max().alias("止"),
    ]))


if __name__ == "__main__":
    main()

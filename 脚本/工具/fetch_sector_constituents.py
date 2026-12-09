"""采集同花顺概念/行业板块的成分股映射 → data/sector_index/constituents.parquet。

数据源: fuyao /api/a-share-index/constituents/ths-stock-list (单次一个板块)
输出: sector (板块代码/名称/tag) | thscode/ticker/name (成分股)

用法: .venv/bin/python 脚本/工具/fetch_sector_constituents.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
OUT = ROOT / "data" / "sector_index" / "constituents.parquet"
API = "https://fuyao.aicubes.cn"


def get_key() -> str:
    key = os.getenv("FUYAO_API_KEY", "").strip()
    if key:
        return key
    for p in [
        ROOT / "external" / "tick-stock-panel" / "data" / "user_data" / "secrets.json",
        ROOT / "external" / "tick-stock-panel" / "data" / "secrets.json",
    ]:
        if p.exists():
            k = json.loads(p.read_text(encoding="utf-8")).get("fuyao_api_key")
            if k:
                return k.strip()
    raise SystemExit("未找到 FUYAO_API_KEY")


KEY = get_key()


def api_get(path: str, params: dict, retries: int = 3) -> dict:
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    last = None
    for a in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"X-api-key": KEY, "User-Agent": "sector-cons/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.loads(r.read())
            if j.get("code") == 0:
                return j.get("data") or {}
            last = j.get("message")
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(1.0 * (a + 1))
    return {"_error": last}


def main() -> None:
    cat = pl.read_parquet(ROOT / "data" / "sector_index" / "catalog.parquet")
    rows = []
    t0 = time.time()
    for i, r in enumerate(cat.iter_rows(named=True)):
        sec = r["thscode"]
        d = api_get("/api/a-share-index/constituents/ths-stock-list", {"thscode": sec})
        if "_error" in d:
            print(f"  {sec} 失败: {d['_error']}")
            continue
        for it in d.get("item") or []:
            rows.append({
                "sector": sec, "sector_name": r["name"], "tag": r["tag"],
                "thscode": it.get("thscode"), "ticker": it.get("ticker"),
                "name": it.get("name"),
            })
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{cat.height}, 成分关系 {len(rows)}, {time.time()-t0:.0f}s", flush=True)
        time.sleep(0.10)

    df = pl.DataFrame(rows)
    df.write_parquet(OUT)
    print(f"\n落盘 {df.height} 条成分关系, {df['sector'].n_unique()} 个板块 → {OUT}")
    print(df.group_by("tag").agg([
        pl.len().alias("成分关系数"),
        pl.col("sector").n_unique().alias("板块数"),
        pl.col("thscode").n_unique().alias("覆盖个股数"),
    ]))


if __name__ == "__main__":
    main()

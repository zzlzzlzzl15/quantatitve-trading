"""每日颈线突破候选 —— 形态 v2 的可执行输出 (前端/API 数据源)。

从 backtest_breakouts 生成的突破事件中, 筛选"最近发生 + 放量确认"的候选:
  - 底部放量突破颈线 → 买入候选 (短线 5-10 日, 检验 t=+3.74)
  - 顶部放量跌破颈线 → 回避名单 (检验 t=-7.25)

同时提供轻量 HTTP API (供前端面板直接调用):
  GET /breakouts?date=YYYY-MM-DD&scope=sector|stock&direction=bottom|top
      → 当日突破候选 JSON
  GET /breakouts/latest?scope=sector
      → 最近 N 个交易日的候选

用法 (直接生成):
  .venv/bin/python -m quantlab.patterns.daily_breakouts --date 2026-11-28 --scope sector
用法 (起服务):
  .venv/bin/python -m quantlab.patterns.daily_breakouts --serve --port 3022
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "reports" / "daily_breakouts"
SECTOR_EVENTS = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
STOCK_EVENTS = ROOT / "reports" / "pattern_events" / "stock_breakouts.parquet"
SECTOR_CATALOG = ROOT / "data" / "sector_index" / "catalog.parquet"
STOCK_INSTRUMENTS = ROOT / "external" / "tick-stock-panel" / "data" / "instruments" / "part.parquet"


def load_events(scope: str) -> pl.DataFrame:
    p = SECTOR_EVENTS if scope == "sector" else ROOT / "reports" / "pattern_events" / "stock_breakouts.parquet"
    if not p.exists():
        return pl.DataFrame()
    df = pl.read_parquet(p)
    for c in ("formed_date", "breakout_date"):
        if c in df.columns and df.schema.get(c) != pl.Date:
            df = df.with_columns(pl.col(c).cast(pl.Date))
    return df


def get_candidates(scope: str, day: date, direction: str | None = None,
                   volume_only: bool = True, lookback_days: int = 5) -> dict:
    """取 day 之前最近 lookback_days 内发生的突破候选。"""
    df = load_events(scope)
    if df.is_empty():
        return {"date": str(day), "scope": scope, "candidates": [], "avoid": [],
                "note": "突破事件数据未生成, 请先运行 backtest_breakouts"}

    # 名称映射
    if scope == "sector":
        if SECTOR_CATALOG.exists():
            cat = pl.read_parquet(SECTOR_CATALOG).rename({"thscode": "symbol"})
            name_map = dict(zip(cat["symbol"], cat["name"]))
        else:
            name_map = {}
    else:
        if STOCK_INSTRUMENTS.exists():
            inst = pl.read_parquet(STOCK_INSTRUMENTS).select(["symbol", "name"])
            name_map = dict(zip(inst["symbol"], inst["name"]))
        else:
            name_map = {}

    start = day - timedelta(days=lookback_days)
    d = df.filter((pl.col("breakout_date") <= day) & (pl.col("breakout_date") >= start))
    if direction:
        d = d.filter(pl.col("direction") == direction)
    if volume_only:
        d = d.filter(pl.col("volume_confirmed"))

    # 同一标的同一形态只保留最近一次
    d = d.sort("breakout_date", descending=True).unique(
        subset=["symbol", "pattern"], keep="first")

    candidates, avoid = [], []
    for r in d.iter_rows(named=True):
        item = {
            "symbol": r["symbol"],
            "name": name_map.get(r["symbol"], r["symbol"]),
            "pattern": r["pattern"],
            "scale": r["scale"],
            "direction": r["direction"],
            "formed": str(r["formed_date"]),
            "breakout": str(r["breakout_date"]),
            "neckline": r["neckline"],
            "breakout_price": r["breakout_price"],
            "height_pct": round(r["height_pct"], 4),
            "target": r["target"],
            "volume_ratio": r["volume_ratio"],
            "volume_confirmed": bool(r["volume_confirmed"]),
            "days_ago": (day - r["breakout_date"]).days,
        }
        if r["direction"] == "top":
            avoid.append(item)
        else:
            candidates.append(item)

    # 买入候选: 放量优先、突破日近优先
    candidates.sort(key=lambda x: (x["days_ago"], -x["volume_ratio"]))
    avoid.sort(key=lambda x: x["days_ago"])
    return {
        "date": str(day), "scope": scope,
        "volume_only": volume_only,
        "candidates": candidates, "avoid": avoid,
        "n_candidates": len(candidates), "n_avoid": len(avoid),
    }


# ── HTTP 服务 ──────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict, code: int = 200):
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path == "/health":
                self._send({"ok": True})
                return
            scope = qs.get("scope", ["sector"])[0]
            day_str = qs.get("date", [date.today().isoformat()])[0]
            day = date.fromisoformat(day_str)
            direction = qs.get("direction", [None])[0]
            vol = qs.get("volume", ["1"])[0] != "0"
            if parsed.path in ("/breakouts", "/breakouts/latest"):
                self._send(get_candidates(scope, day, direction, vol))
                return
            self._send({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            self._send({"error": str(e)}, 500)

    def log_message(self, *a):  # noqa: N802
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--scope", default="sector", choices=["sector", "stock"])
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=3022)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    if args.serve:
        srv = ThreadingHTTPServer((args.host, args.port), Handler)
        print(f"突破候选 API: http://{args.host}:{args.port}/breakouts?scope=sector")
        srv.serve_forever()
        return

    day = date.fromisoformat(args.date) if args.date else date.today()
    res = get_candidates(args.scope, day)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.scope}_{day}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str)[:3000])
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

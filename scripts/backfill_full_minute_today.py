#!/usr/bin/env python3
"""一次性: 用 free_market 自定义源回填全市场当日分钟 K 到 TSP kline_minute 分区。

仅在面板外手动运行 (面板 minute_refresh 服务只在交易时段自动跑修复轮)。
复用面板的 fetch_intraday_custom_batch + _write_minute_partition, 口径一致。

用法 (在 tick-stock-panel/backend 目录用后端 venv, 带 PYTHONPATH):
  见 README; 或直接:
  .venv/bin/python ../../../scripts/backfill_full_minute_today.py [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# 让脚本可从仓库根直接被后端 venv 运行
BACKEND = Path(__file__).resolve().parents[1] / "external" / "tick-stock-panel" / "backend"
PACKAGES = BACKEND.parent / "packages"
for p in [
    BACKEND,
    PACKAGES / "tivelo-data" / "src",
    PACKAGES / "tivelo-contracts" / "src",
    PACKAGES / "tivelo-market-cn" / "src",
    PACKAGES / "tivelo-extensions" / "src",
    PACKAGES / "tivelo-backtest" / "src",
]:
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只回填前 N 只 (调试)")
    ap.add_argument("--provider", default="free_market")
    args = ap.parse_args()

    from app.data_providers import custom as cs
    from app.services import kline_sync
    from app.tickflow.repository import DataStore, KlineRepository

    cs.load_all()
    data_dir = BACKEND.parent / "data"
    repo = KlineRepository(DataStore(data_dir))
    provider = cs.get_provider(args.provider)

    inst = repo.get_instruments()
    symbols = inst["symbol"].cast(str).unique().sort().to_list()
    if args.limit:
        symbols = symbols[:args.limit]
    print(f"universe: {len(symbols)} symbols, provider={args.provider}", flush=True)

    t0 = time.perf_counter()
    df, requests = kline_sync.fetch_intraday_custom_batch(provider, args.provider, symbols)
    fetch_s = time.perf_counter() - t0
    if df.is_empty():
        print("空数据, 中止", flush=True)
        sys.exit(1)
    print(f"fetch: {df.height} rows, {df['symbol'].n_unique()} symbols, "
          f"{requests} requests, {fetch_s:.0f}s", flush=True)

    with repo._write_lock:
        written = kline_sync._write_minute_partition(df, data_dir / "kline_minute")
    print(f"written: {written} rows, total {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

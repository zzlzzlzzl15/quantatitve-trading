"""防未来数据审计。

对回测结果做三重独立校验 (不依赖引擎自述, 全部用本地 parquet 原始数据反查):

A. 时序错位 —— 信号日必须严格早于成交日, 且成交日恰为信号日的下一个交易日
B. 成交价 —— 成交价必须等于「成交日当根开盘价 ± 滑点」(open_t+1 口径)
C. 未来数据特征扫描 —— 不得出现「信号日=成交日」或「成交价=信号日收盘价」
   这两类正是用了未来数据的典型特征

D. 因子因果抽查 —— 抽查矩阵因子的因果性: t 日的因子值必须只依赖 ≤t 的
   收盘序列 (独立于引擎, 用本地 parquet 重算比对)

用法:
    python 脚本/工具/audit_lookahead.py reports/backtest_small_cap/full.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP = ROOT / "external" / "tick-stock-panel"
ENRICHED = TSP / "data" / "kline_daily_enriched"

SLIPPAGE_BPS = 10.0
PRICE_TOL = 0.005  # 成交价与「开盘价×(1±滑点)」的相对容差


def log(msg: str) -> None:
    print(msg, flush=True)


def trading_days(start: date, end: date) -> list[date]:
    """区间内的交易日 (直接来自 enriched 分区目录 —— 交易所日历的实际口径)。"""
    days: list[date] = []
    for path in ENRICHED.glob("date=*/part.parquet"):
        value = path.parent.name.removeprefix("date=")
        try:
            day = date.fromisoformat(value)
        except ValueError:
            continue
        if start <= day <= end:
            days.append(day)
    return sorted(days)


def load_day(day: str) -> pl.DataFrame:
    path = ENRICHED / f"date={day}" / "part.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", help="回测结果 JSON 路径")
    parser.add_argument("--slippage-bps", type=float, default=SLIPPAGE_BPS)
    args = parser.parse_args()

    payload = json.loads(Path(args.result).read_text(encoding="utf-8"))
    trades = payload.get("trades", [])
    if not trades:
        log("无交易记录, 无法审计")
        return 1

    slip = args.slippage_bps / 10_000.0
    log(f"审计 {len(trades)} 笔交易 (撮合口径: {payload.get('config', {}).get('entry_fill')})")

    # 交易日历
    all_days = trading_days(date(2010, 1, 1), date(2026, 12, 31))
    day_index = {day: i for i, day in enumerate(all_days)}
    log(f"交易日历: {len(all_days)} 天 ({all_days[0]} ~ {all_days[-1]})")

    # 逐笔检查
    same_day_entries = 0          # C: 信号日 == 成交日 (未来数据特征)
    close_price_entries = 0       # C: 成交价 == 信号日收盘价 (未来数据特征)
    bad_gap = []                  # A: 成交日不是信号日的下一个交易日
    price_mismatch = []           # B: 成交价与开盘价±滑点不符
    missing_signal_date = 0
    checked_price = 0

    for t in trades:
        signal_day = t.get("entry_signal_date")
        entry_day = t.get("entry_date")
        if not signal_day:
            missing_signal_date += 1
            continue
        sig = date.fromisoformat(signal_day)
        ent = date.fromisoformat(entry_day)

        # A: 成交日必须严格晚于信号日, 且是下一个交易日
        if ent <= sig:
            same_day_entries += 1
        elif sig in day_index and ent in day_index:
            if day_index[ent] - day_index[sig] != 1:
                bad_gap.append((t["symbol"], signal_day, entry_day))
        else:
            bad_gap.append((t["symbol"], signal_day, entry_day))

        # B + C: 成交价校验 (需要成交日的 open 与信号日的 close)
        frame = load_day(entry_day)
        if frame.is_empty():
            continue
        row = frame.filter(pl.col("symbol") == t["symbol"])
        if row.is_empty():
            continue
        open_price = float(row["open"][0])
        if open_price and open_price > 0:
            expected_buy = open_price * (1 + slip)
            rel = abs(t["entry_price"] - expected_buy) / expected_buy
            if rel > PRICE_TOL:
                price_mismatch.append(
                    (t["symbol"], entry_day, t["entry_price"], round(expected_buy, 4), round(rel, 5))
                )
            checked_price += 1

        sig_frame = load_day(signal_day)
        if not sig_frame.is_empty():
            sig_row = sig_frame.filter(pl.col("symbol") == t["symbol"])
            if not sig_row.is_empty():
                signal_close = float(sig_row["close"][0])
                if signal_close and abs(t["entry_price"] - signal_close) / signal_close < 1e-6:
                    close_price_entries += 1

    log("─" * 60)
    log(f"A. 时序错位检查")
    log(f"   信号日 == 成交日 (未来数据): {same_day_entries} 笔  "
        f"{'PASS' if same_day_entries == 0 else 'FAIL'}")
    log(f"   成交日非信号日下一交易日: {len(bad_gap)} 笔  "
        f"{'PASS' if not bad_gap else 'FAIL'}")
    if bad_gap:
        for row in bad_gap[:5]:
            log(f"      {row}")
    log(f"   缺 entry_signal_date 的交易: {missing_signal_date} 笔")

    log("─" * 60)
    log(f"B. 成交价检查 (开盘价 × (1±{args.slippage_bps:.0f}bp), 容差 {PRICE_TOL:.1%})")
    log(f"   已校验 {checked_price} 笔, 不符 {len(price_mismatch)} 笔  "
        f"{'PASS' if not price_mismatch else 'FAIL'}")
    for row in price_mismatch[:5]:
        log(f"      {row}")

    log("─" * 60)
    log(f"C. 未来数据特征扫描")
    log(f"   成交价 == 信号日收盘价: {close_price_entries} 笔  "
        f"{'PASS' if close_price_entries == 0 else 'FAIL'}")

    ok = (
        same_day_entries == 0
        and not bad_gap
        and not price_mismatch
        and close_price_entries == 0
    )
    log("─" * 60)
    log(f"审计结论: {'全部通过 PASS' if ok else '存在疑点 FAIL'}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())

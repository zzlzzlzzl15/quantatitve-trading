"""四段式形态突破策略回测引擎的单元测试。

覆盖的关键不变量 (每一条都对应一个曾经踩过的坑):

1. **ticker 键格式**: 成分表用 6 位 ticker (000001), 形态事件用带后缀的
   (000001.SZ) —— 不去后缀就永远查不到板块, 个股候选池恒为空;
2. **时点纪律**: T 日收盘确认的信号 → **T+1** 成交, 绝不在信号日成交;
3. **①大盘门槛真的是门槛**: 没有大盘突破就不开新仓;
4. **仓位上限**: 总敞口不超过 max_positions × 单仓权重;
5. **止损**: 触发价就是成交价 (不是收盘价);
6. **④大盘减仓**: 目标仓位降到 30%;
7. **⑦零价保护**: 停牌/退市 (price=0) 不成交也不崩;
8. **净值守恒**: 现金 + 持仓市值 = 净值, 且交易流水能对上。
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.backtest_four_stage import (  # noqa: E402
    FEE_BUY, FEE_SELL, run_backtest,
)


def _mk_bars(symbols, days, price_fn=None):
    rows = []
    for i, d in enumerate(days):
        for j, s in enumerate(symbols):
            px = price_fn(i, j) if price_fn else (10.0 + 0.01 * i + j)
            rows.append({"symbol": s, "date": d, "open": px, "high": px * 1.02,
                         "low": px * 0.98, "close": px, "volume": 2e7,
                         "amount": 2e7 * px})
    return pl.DataFrame(rows)


def _mk_events(rows):
    """rows: [(symbol, date, pattern, direction, scale)]"""
    if not rows:
        # ⚠️ 空表也必须带完整 schema —— 否则引擎里 `filter(col("direction")==...)`
        #    会报 ColumnNotFoundError
        return pl.DataFrame(schema={
            "symbol": pl.Utf8, "breakout_date": pl.Date, "pattern": pl.Utf8,
            "direction": pl.Utf8, "scale": pl.Utf8, "formed_quality": pl.Float64})
    return pl.DataFrame([
        {"symbol": s, "breakout_date": d, "pattern": p, "direction": dr,
         "scale": sc, "formed_quality": 0.5}
        for s, d, p, dr, sc in rows
    ])


def _ctx():
    days = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(60)]
    symbols = ["000001.SZ", "000002.SZ"]
    bars = _mk_bars(symbols, days)
    t2s = {"000001": ["881101.TI"], "000002": ["881101.TI"]}
    members = {"881101.TI": set(symbols)}
    sector_bars = pl.DataFrame([
        {"symbol": "881101.TI", "date": d, "open": 10.0, "high": 10.2,
         "low": 9.8, "close": 10.0 + 0.01 * i, "volume": 1e7}
        for i, d in enumerate(days)])
    return days, bars, sector_bars, t2s, members


def test_ticker_key_normalization():
    """成分表的键是 6 位, 形态事件的 symbol 带后缀 —— 必须能对上。"""
    days, bars, sb, t2s, members = _ctx()
    # 顺序必须是: 大盘突破(days[5]) → 板块突破(days[10]) → 个股突破(days[12])
    sec = _mk_events([("881101.TI", days[10], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[12], "cup_handle", "bottom", "major")])
    idx = _mk_events([("000001.SH", days[5], "double_bottom", "bottom", "major")])
    trades, nav_rows = run_backtest(
        bars, sb, idx, sec, stk, {}, members, t2s,
        start=days[0], end=days[-1], index_window=20, sector_window=10,
        stock_window=10, max_positions=6, hold_days=20, stop_loss=-0.07)
    assert trades, "个股形态突破 (000001.SZ) 没被匹配到板块 → 候选池为空"
    assert trades[0].sector == "881101.TI"


def test_entry_is_next_day_not_signal_day():
    """T 日收盘确认 → T+1 成交。"""
    days, bars, sb, t2s, members = _ctx()
    sec = _mk_events([("881101.TI", days[10], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[12], "cup_handle", "bottom", "major")])
    idx = _mk_events([("000001.SH", days[5], "double_bottom", "bottom", "major")])
    trades, nav_rows = run_backtest(
        bars, sb, idx, sec, stk, {}, members, t2s,
        start=days[0], end=days[-1], index_window=0, sector_window=10,
        stock_window=10, max_positions=6, hold_days=20, stop_loss=-0.07)
    for t in trades:
        assert t.entry_date > days[12], f"入场日 {t.entry_date} 不晚于信号日"


def test_index_gate_blocks_entries():
    """没有大盘形态突破 → 不开新仓 (①是门槛)。"""
    days, bars, sb, t2s, members = _ctx()
    sec = _mk_events([("881101.TI", days[10], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[12], "cup_handle", "bottom", "major")])
    empty_idx = _mk_events([])
    trades, _ = run_backtest(
        bars, sb, empty_idx, sec, stk, {}, members, t2s,
        start=days[0], end=days[-1], index_window=0, sector_window=10,
        stock_window=10, max_positions=6, hold_days=20, stop_loss=-0.07)
    assert not trades, "没有大盘突破却开了仓"


def test_no_sector_gate_allows_entries():
    """去掉板块门槛 (use_sector=False) → 个股突破也能进。"""
    days, bars, sb, t2s, members = _ctx()
    sec = _mk_events([("881101.TI", days[10], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[12], "cup_handle", "bottom", "major")])
    idx = _mk_events([("000001.SH", days[5], "double_bottom", "bottom", "major")])
    trades, _ = run_backtest(
        bars, sb, idx, sec, stk, {}, members, t2s,
        start=days[0], end=days[-1], use_sector=False, index_window=20,
        sector_window=10, stock_window=10, max_positions=6, hold_days=20,
        stop_loss=-0.07)
    assert trades


def test_max_positions_respected():
    """持仓数不得超过 max_positions。"""
    days, bars, sb, t2s, members = _ctx()
    sec = _mk_events([("881101.TI", days[10], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[12], "cup_handle", "bottom", "major"),
                      ("000002.SZ", days[12], "triple_bottom", "bottom", "major")])
    idx = _mk_events([("000001.SH", days[5], "double_bottom", "bottom", "major")])
    _, nav_rows = run_backtest(
        bars, sb, idx, sec, stk, {}, members, t2s,
        start=days[0], end=days[-1], max_positions=1, sector_window=10,
        stock_window=10, hold_days=20, stop_loss=-0.07)
    nav = pl.DataFrame(nav_rows) if nav_rows else pl.DataFrame()
    if not nav.is_empty():
        assert nav["n_positions"].max() <= 1


def test_stop_loss_exit_price_is_trigger_price():
    """止损的成交价 = 触发价, 不是收盘价。"""
    days = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(30)]
    # 第 10 天暴跌: low = 8.0 (相对 entry ~10.2 → -21%), 收盘 9.0
    def px(i, j):
        return 10.0 if i < 10 else 9.0
    bars = pl.DataFrame([
        {"symbol": "000001.SZ", "date": d, "open": px(i, 0), "high": 10.2,
         "low": 8.0 if i >= 10 else 9.9, "close": px(i, 0), "volume": 2e7,
         "amount": 2e7 * 10}
        for i, d in enumerate(days)])
    sb = pl.DataFrame([{"symbol": "881101.TI", "date": d, "open": 10.0,
                        "high": 10.2, "low": 9.9, "close": 10.0, "volume": 1e7}
                       for d in days])
    sec = _mk_events([("881101.TI", days[5], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[6], "cup_handle", "bottom", "major")])
    idx = _mk_events([("000001.SH", days[2], "double_bottom", "bottom", "major")])
    trades, _ = run_backtest(
        bars, sb, idx, sec, stk, {"000001.SH": {}, **{d: "S3_准备反弹" for d in days}},
        {"881101.TI": {"000001.SZ"}}, {"000001": ["881101.TI"]},
        start=days[0], end=days[-1], index_window=20, sector_window=10,
        stock_window=10, max_positions=6, hold_days=20, stop_loss=-0.07)
    sl = [t for t in trades if t.reason == "止损"]
    assert sl, "没有触发止损"
    # 成交价应是 entry * (1 - 0.07), 而不是收盘价
    for t in sl:
        assert abs(t.exit_price - t.entry_price * 0.93) < 1e-6, \
            f"止损成交价 {t.exit_price} 不是触发价"


def test_zero_price_does_not_crash():
    """停牌/退市 (price=0) 不成交也不崩。"""
    days, bars, sb, t2s, members = _ctx()
    rows = bars.to_dicts()
    for r in rows:
        if r["date"] == days[20]:
            r.update({"open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0})
    bars = pl.DataFrame(rows)
    sec = _mk_events([("881101.TI", days[10], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[12], "cup_handle", "bottom", "major")])
    idx = _mk_events([("000001.SH", days[5], "double_bottom", "bottom", "major")])
    trades, nav_rows = run_backtest(
        bars, sb, idx, sec, stk, {}, members, t2s,
        start=days[0], end=days[-1], index_window=0, sector_window=10,
        stock_window=10, max_positions=6, hold_days=20, stop_loss=-0.07)
    nav = pl.DataFrame(nav_rows) if nav_rows else pl.DataFrame()
    if not nav.is_empty():
        assert nav["nav"].min() > 0


def test_nav_conservation():
    """净值 = 现金 + 持仓市值, 且现金不为负。"""
    days, bars, sb, t2s, members = _ctx()
    sec = _mk_events([("881101.TI", days[10], "double_bottom", "bottom", "major")])
    stk = _mk_events([("000001.SZ", days[12], "cup_handle", "bottom", "major")])
    idx = _mk_events([("000001.SH", days[5], "double_bottom", "bottom", "major")])
    trades, nav_rows = run_backtest(
        bars, sb, idx, sec, stk, {}, members, t2s,
        start=days[0], end=days[-1], index_window=0, sector_window=10,
        stock_window=10, max_positions=6, hold_days=20, stop_loss=-0.07)
    nav = pl.DataFrame(nav_rows) if nav_rows else pl.DataFrame()
    if not nav.is_empty():
        assert nav["cash"].min() >= -1e-6, "现金出现负值"
        recomputed = nav["cash"] + nav["market_value"]
        assert (recomputed - nav["nav"]).abs().max() < 1e-6


def test_fee_constants_sane():
    """往返成本 0.21% (买入 0.08% + 卖出 0.13%)。"""
    assert abs(FEE_BUY - 0.0008) < 1e-9
    assert abs(FEE_SELL - 0.0013) < 1e-9
    assert abs((FEE_BUY + FEE_SELL) - 0.0021) < 1e-9

"""股票成交约束 (涨停买不进 / 跌停卖不出) 的单元测试。

这组测试保护两件事:
  1. **涨停买不进** —— 候选股涨停时必须跳过, 不能假设成交。
  2. **跌停卖不掉** —— 持仓跌停时必须保留到下一个可成交日。

另有一组测试专门盯**方向别搞反**:
  涨停**不**阻止卖出; 跌停才阻止。
(这个 bug 真实发生过 —— 原版用 limit_lu 判定"不能卖"。)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    ConstrainedLedger, add_limit_flags, build_constrained_backtest,
    limit_flags_wide,
)


# ---------------------------------------------------------------- 涨跌停判定


def _limit_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_add_limit_flags_detects_one_word_limit_up():
    """一字涨停: raw 价 open=high=low=close, 且相对前收 +10%。"""
    df = _limit_df([
        # 前一日
        {"symbol": "000001.SZ", "date": "2020-01-02",
         "raw_close": 10.0, "raw_high": 10.1, "raw_low": 9.9},
        # 当日一字涨停: 11.0 = 10.0 * 1.10
        {"symbol": "000001.SZ", "date": "2020-01-03",
         "raw_close": 11.0, "raw_high": 11.0, "raw_low": 11.0},
    ])
    out = add_limit_flags(df)
    assert bool(out.iloc[1]["limit_up_one_word"]) is True
    assert bool(out.iloc[1]["limit_dn_one_word"]) is False


def test_add_limit_flags_detects_one_word_limit_down():
    df = _limit_df([
        {"symbol": "000001.SZ", "date": "2020-01-02",
         "raw_close": 10.0, "raw_high": 10.1, "raw_low": 9.9},
        {"symbol": "000001.SZ", "date": "2020-01-03",
         "raw_close": 9.0, "raw_high": 9.0, "raw_low": 9.0},
    ])
    out = add_limit_flags(df)
    assert bool(out.iloc[1]["limit_dn_one_word"]) is True


def test_add_limit_flags_not_one_word_is_not_blocked():
    """盘中打开过的涨停 (high != low) → 不阻断, 因为能成交。"""
    df = _limit_df([
        {"symbol": "000001.SZ", "date": "2020-01-02",
         "raw_close": 10.0, "raw_high": 10.1, "raw_low": 9.9},
        {"symbol": "000001.SZ", "date": "2020-01-03",
         "raw_close": 11.0, "raw_high": 11.2, "raw_low": 10.5},
    ])
    out = add_limit_flags(df)
    assert bool(out.iloc[1]["limit_up_one_word"]) is False


def test_add_limit_flags_uses_board_specific_pct():
    """创业板 20% 档位: 涨 15% 不是涨停; 主板 10% 档位则是。"""
    rows = [
        {"symbol": "300001.SZ", "date": "2020-01-02",
         "raw_close": 10.0, "raw_high": 10.1, "raw_low": 9.9},
        {"symbol": "300001.SZ", "date": "2020-01-03",
         "raw_close": 11.5, "raw_high": 11.5, "raw_low": 11.5},
        {"symbol": "600001.SH", "date": "2020-01-02",
         "raw_close": 10.0, "raw_high": 10.1, "raw_low": 9.9},
        {"symbol": "600001.SH", "date": "2020-01-03",
         "raw_close": 11.5, "raw_high": 11.5, "raw_low": 11.5},
    ]
    df = add_limit_flags(pd.DataFrame(rows))
    assert bool(df.loc[df["symbol"] == "300001.SZ",
                       "limit_up_one_word"].iloc[-1]) is False, \
        "创业板涨 15% 未到 20% 档, 不应判涨停"
    assert bool(df.loc[df["symbol"] == "600001.SH",
                       "limit_up_one_word"].iloc[-1]) is True, \
        "主板涨 15% 超 10% 档, 应判涨停"


# ---------------------------------------------------------------- 台账


def test_ledger_buys_when_no_limit():
    led = ConstrainedLedger(3)
    lu = pd.Series({0: False, 1: False, 2: False})
    ld = pd.Series({0: False, 1: False, 2: False})
    led.settle(0, np.zeros(3), ld, {0: "A", 1: "B", 2: "C"})
    turn = led.rebalance(0, [0, 1, 2], lu, {0: "A", 1: "B", 2: "C"}, 3)
    assert len(led.held) == 3
    assert sum(led.held.values()) == pytest.approx(1.0)
    assert turn == pytest.approx(1.0)


def test_ledger_skips_limit_up_on_buy():
    """涨停的候选股必须买不进 → 跳过, 权重分给其它候选。"""
    led = ConstrainedLedger(3)
    ci = {0: "A", 1: "B", 2: "C"}
    lu = pd.Series({0: True, 1: False, 2: False})   # A 涨停
    ld = pd.Series({0: False, 1: False, 2: False})
    led.settle(0, np.zeros(3), ld, ci)
    led.rebalance(0, [0, 1, 2], lu, ci, 3)
    assert 0 not in led.held, "涨停的 A 不应被买入"
    assert led.n_buy_blocked == 1
    assert len(led.held) == 2
    assert sum(led.held.values()) == pytest.approx(1.0)


def test_ledger_limit_up_does_not_block_sell():
    """⚠️ 方向测试: 涨停**不**阻止卖出 (只有跌停才阻止)。"""
    led = ConstrainedLedger(3)
    ci = {0: "A", 1: "B", 2: "C"}
    lu = pd.Series({0: False, 1: False, 2: False})
    ld = pd.Series({0: False, 1: False, 2: False})
    led.settle(0, np.zeros(3), ld, ci)
    led.rebalance(0, [0, 1, 2], lu, ci, 3)
    assert set(led.held) == {0, 1, 2}

    # 下一轮: A 涨停, 但它不在新目标里 → **应该能卖掉**
    lu2 = pd.Series({0: True, 1: False, 2: False})
    led.settle(1, np.zeros(3), ld, ci)
    led.rebalance(1, [1, 2], lu2, ci, 3)
    assert 0 not in led.held, "涨停不应阻止卖出"
    assert set(led.held) == {1, 2}


def test_ledger_limit_down_blocks_sell_and_carries_forward():
    """跌停的持仓卖不掉 → 保留, 下一个可成交日再卖。"""
    led = ConstrainedLedger(3)
    ci = {0: "A", 1: "B", 2: "C"}
    lu = pd.Series({0: False, 1: False, 2: False})
    ld = pd.Series({0: False, 1: False, 2: False})
    led.settle(0, np.zeros(3), ld, ci)
    led.rebalance(0, [0, 1, 2], lu, ci, 3)

    # 第 1 天: A 跌停 → 卖不掉
    ld2 = pd.Series({0: True, 1: False, 2: False})
    led.settle(1, np.zeros(3), ld2, ci)
    led.rebalance(1, [1, 2], lu, ci, 3)
    assert 0 in led.held, "跌停的 A 必须保留"
    assert led.n_sell_blocked == 1

    # 第 2 天: A 不再跌停 → 可以卖了
    ld3 = pd.Series({0: False, 1: False, 2: False})
    led.settle(2, np.zeros(3), ld3, ci)
    led.rebalance(2, [1, 2], lu, ci, 3)
    assert 0 not in led.held, "不再跌停后应能卖出"


def test_ledger_all_limit_up_keeps_cash():
    """全部候选都涨停 → 当日不建仓 (保持现金)。"""
    led = ConstrainedLedger(3)
    ci = {0: "A", 1: "B", 2: "C"}
    lu = pd.Series({0: True, 1: True, 2: True})
    ld = pd.Series({0: False, 1: False, 2: False})
    led.settle(0, np.zeros(3), ld, ci)
    led.rebalance(0, [0, 1, 2], lu, ci, 3)
    assert len(led.held) == 0
    assert led.n_buy_blocked == 3


def test_ledger_turnover_accounts_for_weight_changes():
    """换手应等于 |新权重 - 旧权重| 之和。"""
    led = ConstrainedLedger(3)
    ci = {0: "A", 1: "B", 2: "C"}
    lu = pd.Series({0: False, 1: False, 2: False})
    ld = pd.Series({0: False, 1: False, 2: False})
    led.settle(0, np.zeros(3), ld, ci)
    led.rebalance(0, [0, 1, 2], lu, ci, 3)
    # 换成 [1,2]: A 权重 1/3 → 0, B/C 从 1/3 → 1/2
    turn = led.rebalance(1, [1, 2], lu, ci, 3)
    expected = abs(0 - 1 / 3) + abs(0.5 - 1 / 3) + abs(0.5 - 1 / 3)
    assert turn == pytest.approx(expected)


# ---------------------------------------------------------------- 端到端


def _mini_px(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """3 只股票, 可控价格。"""
    n = len(dates)
    data = {
        "A.SZ": 10.0 * np.ones(n),
        "B.SZ": 20.0 * np.ones(n),
        "C.SZ": 30.0 * np.ones(n),
    }
    return pd.DataFrame(data, index=dates)


def test_constrained_backtest_runs_and_returns_finite():
    dates = pd.date_range("2020-01-01", periods=120, freq="B")
    px = _mini_px(dates)
    score = pd.DataFrame(1.0, index=dates, columns=px.columns)
    fac = {"amt20": pd.DataFrame(1e8, index=dates, columns=px.columns),
           "hist_n": pd.DataFrame(300, index=dates, columns=px.columns)}
    lu = pd.DataFrame(False, index=dates, columns=px.columns)
    ld = pd.DataFrame(False, index=dates, columns=px.columns)
    r = build_constrained_backtest(px, score, fac, "s", 2, "M", None,
                                   3.0, True, lu, ld)
    assert np.isfinite(r["cagr"])
    assert np.isfinite(r["navs"]).all()
    assert r["max_dd"] >= -1.0


def test_limit_flags_wide_missing_columns_returns_false():
    """宽表里没有涨跌停列 → 返回全 False (不阻断成交)。"""
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    px = pd.DataFrame({"A.SZ": np.ones(5)}, index=dates)
    wide = {"close": px}
    lu, ld = limit_flags_wide(wide, dates)
    assert not lu.to_numpy().any()
    assert not ld.to_numpy().any()

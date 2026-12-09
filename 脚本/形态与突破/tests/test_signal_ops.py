"""signal_ops / v2_rules 的单元测试。"""
from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest

from quantlab.patterns.signal_ops import (
    feature_between, feature_gt, feature_in, feature_le, signals_all, signals_any,
    signals_not,
)
from quantlab.patterns.v2_rules import (
    ENTRY_ANY, ENTRY_VOLUME_CONFIRMED, EXIT_ANY, entry_walkforward,
    evaluate_rules, exit_walkforward, rule_report,
)


def test_signals_all_and_any():
    a = np.array([True, False, True, False])
    b = np.array([True, True, False, False])
    data = {"a": a, "b": b}
    assert signals_all(feature_gt("a", 0), feature_gt("b", 0))(data).tolist() == \
        [True, False, False, False]
    assert signals_any(feature_gt("a", 0), feature_gt("b", 0))(data).tolist() == \
        [True, True, True, False]


def test_signals_not():
    data = {"a": np.array([True, False])}
    assert signals_not(feature_gt("a", 0))(data).tolist() == [False, True]


def test_operator_overloads_match_functions():
    data = {"a": np.array([True, False]), "b": np.array([False, False])}
    fa, fb = feature_gt("a", 0), feature_gt("b", 0)
    assert (fa & fb)(data).tolist() == signals_all(fa, fb)(data).tolist()
    assert (fa | fb)(data).tolist() == signals_any(fa, fb)(data).tolist()
    assert (~fa)(data).tolist() == signals_not(fa)(data).tolist()


def test_feature_in_handles_strings_and_numbers():
    data = {"s": np.array(["a", "b", "c"]), "n": np.array([1.0, 2.0, 3.0])}
    assert feature_in("s", ("a", "c"))(data).tolist() == [True, False, True]
    assert feature_in("n", (2.0,))(data).tolist() == [False, True, False]


def test_feature_between_and_le():
    data = {"x": np.array([0.0, 1.0, 2.0, 3.0])}
    assert feature_between("x", 1.0, 2.0)(data).tolist() == [False, True, True, False]
    assert feature_le("x", 1.0)(data).tolist() == [True, True, False, False]


def test_named_expression_keeps_audit_chain():
    sig = signals_all(feature_gt("a", 1), signals_any(feature_gt("b", 2), feature_gt("c", 3)))
    assert sig.describe().startswith("all(")
    assert "any(" in sig.describe()


# ── v2_rules ──────────────────────────────────────────────────────────────

def _frame() -> pl.DataFrame:
    return pl.DataFrame({
        "direction": ["bottom", "top", "bottom", "top"],
        "pattern": ["double_bottom", "double_top", "triple_bottom", "triple_top"],
        "scale": ["minor", "major", "major", "grand"],
        "breakout_date": pl.Series(
            [datetime.date(2024, 3, 1), datetime.date(2024, 4, 1),
             datetime.date(2025, 3, 1), datetime.date(2025, 4, 1)],
            dtype=pl.Date),
        "volume_confirmed": [True, False, True, True],
    })


def test_entry_any_selects_only_bottom():
    hit = evaluate_rules(ENTRY_ANY, _frame())
    assert hit.tolist() == [True, False, True, False]


def test_exit_any_selects_only_top():
    hit = evaluate_rules(EXIT_ANY, _frame())
    assert hit.tolist() == [False, True, False, True]


def test_entry_volume_confirmed():
    hit = evaluate_rules(ENTRY_VOLUME_CONFIRMED, _frame())
    assert hit.tolist() == [True, False, True, False]


def test_walkforward_whitelist_is_year_scoped():
    """同一 (形态, 级别) 在不同年份的白名单归属可以不同 —— 这正是 walk-forward 的意义。"""
    frame = _frame()
    wl = {"2024": {"double_bottom|minor"}, "2025": {"triple_bottom|major"}}
    hit = evaluate_rules(entry_walkforward(wl), frame)
    assert hit.tolist() == [True, False, True, False]
    # 只给 2024 年白名单 → 2025 年的同类事件不应命中
    hit2 = evaluate_rules(entry_walkforward({"2024": {"triple_bottom|major"}}), frame)
    assert hit2.tolist() == [False, False, False, False]


def test_walkforward_avoid_whitelist():
    frame = _frame()
    wl = {"2024": {"double_top|major"}, "2025": {"triple_top|grand"}}
    hit = evaluate_rules(exit_walkforward(wl), frame)
    assert hit.tolist() == [False, True, False, True]


def test_rule_report_shape():
    rep = rule_report({"entry_any": ENTRY_ANY}, _frame())
    assert rep["entry_any"]["hits"] == 2
    assert 0.0 <= rep["entry_any"]["rate"] <= 1.0

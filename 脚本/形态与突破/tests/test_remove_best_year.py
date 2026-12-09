"""剔除最好一年检验的单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)


def test_detects_single_year_dependence():
    """收益集中在一年 → 必须判定为不通过。"""
    r = check_remove_best_year({2022: 0.001, 2023: 0.002, 2024: 0.60, 2025: 0.001})
    assert r["剔除年"] == 2024
    assert r["通过"] is False
    assert "时段依赖" in r["说明"]


def test_passes_when_balanced():
    """收益均匀分布 → 通过。"""
    r = check_remove_best_year({2022: 0.05, 2023: 0.04, 2024: 0.06, 2025: 0.03})
    assert r["通过"] is True
    assert r["剔除年"] == 2024
    assert r["剔除后均值"] > 0


def test_negative_original_fails():
    """原始均值已为负 → 不通过。"""
    r = check_remove_best_year({2022: -0.02, 2023: -0.01, 2024: 0.05, 2025: -0.03})
    assert r["通过"] is False


def test_too_few_years_returns_none():
    """年份太少 → 无法检验 (返回 None, 不是 False)。"""
    r = check_remove_best_year({2024: 0.6, 2025: 0.1})
    assert r["通过"] is None


def test_nan_years_ignored():
    """NaN 年份要忽略。"""
    r = check_remove_best_year({2022: 0.05, 2023: float("nan"), 2024: 0.60, 2025: 0.01})
    assert r["剔除年"] == 2024
    assert r["通过"] is False


def test_format_check():
    """格式化输出带标记。"""
    ok = format_check(check_remove_best_year({2022: 0.05, 2023: 0.04, 2024: 0.06, 2025: 0.03}))
    bad = format_check(check_remove_best_year({2022: 0.001, 2023: 0.002, 2024: 0.6, 2025: 0.001}))
    assert ok.startswith("✅")
    assert bad.startswith("❌")

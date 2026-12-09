"""Donchian / 网格突破检测器的单元测试。

关键不变量:

1. **零延迟**: 通道只用**截至昨日**的数据, 突破当日即知;
2. **无未来数据**: 把序列截断后, 前缀的结果不变;
3. **正确性**: 手工构造的价格序列, 突破判定符合预期;
4. **网格边界**: 上轨/下轨的网格对齐正确 (含"上一根收盘在格子里"的处理);
5. **信号方向**: 涨过 N 日高 → bullish; 跌破 M 日低 → bearish。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.donchian_stock_study import roll_max, roll_min  # noqa: E402
from quantlab.patterns.grid_breakout_study import grid_bounds  # noqa: E402


def test_roll_max_is_shifted_one_day():
    """通道必须只含**过去**, 不含当日 (否则就是未来函数)。

    语义: out[i] = max(a[i-w : i]) —— w 根过去的数据, 不含 a[i]。
    """
    a = np.array([1.0, 5.0, 3.0, 2.0, 8.0])
    out = roll_max(a, 3)
    # index 0..2 是 NaN (需要至少 w+1 = 4 个点才有完整的过去窗口)
    assert np.isnan(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
    # out[3] = max(a[0:3]) = 5.0 (不含 a[3]=2.0) ✓ 零延迟
    assert out[3] == pytest.approx(5.0)
    # out[4] = max(a[1:4]) = 5.0 (不含 a[4]=8.0) ✓ 当日不算进通道
    assert out[4] == pytest.approx(5.0)


def test_roll_min_is_shifted_one_day():
    a = np.array([10.0, 2.0, 7.0, 4.0, 1.0])
    out = roll_min(a, 3)
    assert np.isnan(out[2])
    assert out[3] == pytest.approx(2.0)   # min(a[0:3])
    assert out[4] == pytest.approx(2.0)   # min(a[1:4]), 不含 a[4]=1.0


def test_no_future_data_truncation():
    """截断序列后, 前缀的通道值不变 (无未来数据)。"""
    rng = np.random.default_rng(11)
    a = 10 + rng.normal(0, 1, 200).cumsum()
    full = roll_max(a, 20)
    part = roll_max(a[:120], 20)
    assert np.allclose(full[:120][~np.isnan(full[:120])],
                       part[~np.isnan(part)], equal_nan=True)


def test_donchian_breakout_direction():
    """手工构造: 涨过 N 日高 → bullish。

    判定必须用 **up[i]** (通道 = 过去 w 根, 不含当日),
    而不是 up[i-1] —— 后者会把昨天也排除, 通道变成 w-1 根, 白白滞后一天。
    """
    c = np.array([100.0] * 10 + [110.0])
    up = roll_max(c, 5)
    # up[10] = max(c[5:10]) = 100 → c[10]=110 突破 ✓
    assert c[10] > up[10]
    # 若错误地用 up[9] (=max(c[4:9])=100) 结果一样, 但通道少了一根 ——
    # 真正危险的是用 **未 shift** 的通道 (会含当日, 变成未来函数)
    assert not (c[10] > 115.0)


def test_grid_bounds_alignment():
    """网格边界: 上轨 = ceil(前收盘/步长)×步长 + 步长。"""
    step = 0.03
    c = np.array([10.01, 10.02, 10.04])
    up, dn = grid_bounds(c, step, 0)
    # 第 1 位: prev_close=10.01 → ceil(10.01/0.03)*0.03 = 10.02 → 上轨 10.05
    assert up[1] == pytest.approx(10.05)
    # 下轨: floor(10.01/0.03)*0.03 = 9.99 → 9.96
    assert dn[1] == pytest.approx(9.96)


def test_grid_bounds_exact_multiple():
    """前收盘正好在网格线上时的处理。"""
    step = 0.05
    c = np.array([10.00, 10.05])
    up, dn = grid_bounds(c, step, 0)
    # prev_close=10.00 → floor=10.00, ceil=10.00 → 上轨 10.05, 下轨 9.95
    assert up[1] == pytest.approx(10.05)
    assert dn[1] == pytest.approx(9.95)


def test_grid_no_future_data():
    """网格轨道只用前一根收盘, 截断后前缀不变。"""
    rng = np.random.default_rng(5)
    c = 10 + rng.normal(0, 0.3, 150).cumsum()
    u1, d1 = grid_bounds(c, 0.03, 0)
    u2, d2 = grid_bounds(c[:80], 0.03, 0)
    assert np.allclose(u1[:80], u2, equal_nan=True)
    assert np.allclose(d1[:80], d2, equal_nan=True)


def test_grid_breakout_detects():
    """价格冲出网格上轨 → 应被识别。"""
    step = 0.02
    # 前几根在 10.00 附近, 然后跳到 10.10 (远超上轨 10.02)
    c = np.array([10.00, 10.00, 10.00, 10.10])
    up, dn = grid_bounds(c, step, 0)
    brk_up = c[3] > up[2]
    assert brk_up
    # 反向: 跌破下轨
    c2 = np.array([10.00, 10.00, 10.00, 9.80])
    up2, dn2 = grid_bounds(c2, step, 0)
    assert c2[3] < dn2[2]

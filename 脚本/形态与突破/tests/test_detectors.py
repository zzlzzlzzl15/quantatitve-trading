"""形态检测器测试 —— 用参数化合成数据构造标准形态。

原则:
  - 每个用例用 `synth` 生成**明确标准**的形态, 断言检出;
  - 再用**明确不是形态**的数据 (单边趋势/横盘), 断言不检出 (防假阳性);
  - 形态的深度/反弹幅度由生成参数控制, 测试断言与生成参数一致, 不会漂移。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlab.patterns.detectors.base import (  # noqa: E402
    DOUBLE_BOTTOM, DOUBLE_TOP, HEAD_SHOULDER_BOTTOM, INVERSE_HEAD_SHOULDER,
    TRIPLE_BOTTOM, TRIPLE_TOP,
)
from quantlab.patterns.detectors.double import detect_double  # noqa: E402
from quantlab.patterns.detectors.head_shoulder import detect_head_shoulder  # noqa: E402
from quantlab.patterns.detectors.triple import detect_triple  # noqa: E402
from quantlab.patterns.tests import synth  # noqa: E402


# ── 双底 / 双顶 ──────────────────────────────────────
def test_double_bottom_detected():
    c, pl, ph = synth.build_double_bottom()
    h, l = synth.with_shadow(c)
    hit = detect_double(c, h, l, pl, ph, key=DOUBLE_BOTTOM)
    assert hit.found, "标准双底应被检出"
    assert hit.quality > 0.2
    assert len(hit.points) == 3
    assert hit.neckline is not None


def test_double_top_detected():
    c, pl, ph = synth.build_double_top()
    h, l = synth.with_shadow(c)
    hit = detect_double(c, h, l, pl, ph, key=DOUBLE_TOP)
    assert hit.found, "标准双顶应被检出"
    assert len(hit.points) == 3


def test_double_bottom_not_detected_on_downtrend():
    c = [float(x) for x in range(100, 70, -1)]
    h, l = synth.with_shadow(c)
    hit = detect_double(c, h, l, [5, 20], [], key=DOUBLE_BOTTOM)
    assert not hit.found, "单边下跌不应判为双底"


def test_double_bottom_price_tolerance():
    """两底价差过大 (超过 5% 容差) 不应检出。"""
    c, pl, ph = synth.build_double_bottom(bottom=88.0)
    # 把第二个底改成明显更低
    c2 = list(c)
    c2[pl[1]] = 78.0
    h, l = synth.with_shadow(c2)
    hit = detect_double(c2, h, l, pl, ph, key=DOUBLE_BOTTOM)
    assert not hit.found, "两底价差超容差, 不应检出"


# ── 头肩底 / 倒头肩 ──────────────────────────────────
def test_head_shoulder_bottom_detected():
    c, pl, ph = synth.build_head_shoulder_bottom()
    h, l = synth.with_shadow(c)
    # 头肩底: 肩/头/肩是三个**低点** (头最低), 颈线连接中间两个**反弹高点**。
    # 检测器语义: pivot_lows = 肩/头/肩, pivot_highs = 颈线点。
    # 合成夹具已按该语义命名, 直接按 (pl, ph) 传入 —— 不再交换。
    hit = detect_head_shoulder(c, h, l, pl, ph, key=HEAD_SHOULDER_BOTTOM)
    assert hit.found, "标准头肩底应被检出"
    assert len(hit.points) == 5
    roles = [p["role"] for p in hit.points]
    assert roles == ["左肩", "颈线点1", "头", "颈线点2", "右肩"]


def test_inverse_head_shoulders_detected():
    c, pl, ph = synth.build_inverse_head_shoulders()
    h, l = synth.with_shadow(c)
    # 倒头肩: 肩/头/肩是三个**高点** (头最高), 颈线连接中间两个**回落低点**。
    # 检测器语义: pivot_highs = 肩/头/肩, pivot_lows = 颈线点。
    hit = detect_head_shoulder(c, h, l, pl, ph, key=INVERSE_HEAD_SHOULDER)
    assert hit.found, "标准倒头肩应被检出"


def test_head_shoulder_requires_head_extreme():
    """头不是最极端 (比肩还极端) 时不应检出。"""
    c, pl, ph = synth.build_head_shoulder_bottom()
    c2 = list(c)
    # pl = 肩/头/肩 (三个低点), 头在 pl[1]
    c2[pl[1]] = c[pl[2]] + 5.0        # 把"头"抬到比肩高
    h, l = synth.with_shadow(c2)
    hit = detect_head_shoulder(c2, h, l, pl, ph, key=HEAD_SHOULDER_BOTTOM)
    assert not hit.found, "头不极端时不应检出头肩底"


# ── 三尊底 / 三重顶 ──────────────────────────────────
def test_triple_bottom_detected():
    c, pl, ph = synth.build_triple_bottom()
    h, l = synth.with_shadow(c)
    hit = detect_triple(c, h, l, pl, ph, key=TRIPLE_BOTTOM)
    assert hit.found, "标准三尊底应被检出"
    assert len(hit.points) == 5


def test_triple_top_detected():
    c, pl, ph = synth.build_triple_top()
    h, l = synth.with_shadow(c)
    hit = detect_triple(c, h, l, pl, ph, key=TRIPLE_TOP)
    assert hit.found, "标准三重顶应被检出"
    assert len(hit.points) == 5


def test_triple_bottom_price_tolerance():
    """三个底高度差异过大不应检出。"""
    c, pl, ph = synth.build_triple_bottom()
    c2 = list(c)
    c2[pl[2]] = 78.0
    h, l = synth.with_shadow(c2)
    hit = detect_triple(c2, h, l, pl, ph, key=TRIPLE_BOTTOM)
    assert not hit.found, "三底价差超容差, 不应检出"


# ── 通用健壮性 ───────────────────────────────────────
@pytest.mark.parametrize("key", [DOUBLE_BOTTOM, DOUBLE_TOP])
def test_detectors_handle_empty_input(key):
    hit = detect_double([], [], [], [], [], key=key)
    assert not hit.found


@pytest.mark.parametrize("key", [HEAD_SHOULDER_BOTTOM, INVERSE_HEAD_SHOULDER])
def test_head_shoulder_handle_empty(key):
    hit = detect_head_shoulder([], [], [], [], [], key=key)
    assert not hit.found


def test_detectors_handle_flat_series():
    """横盘直线不应产生任何形态。"""
    c = [100.0] * 40
    h, l = synth.with_shadow(c)
    for fn, kw in [
        (detect_double, {"key": DOUBLE_BOTTOM}),
        (detect_head_shoulder, {"key": HEAD_SHOULDER_BOTTOM}),
        (detect_triple, {"key": TRIPLE_BOTTOM}),
    ]:
        hit = fn(c, h, l, [], [], **kw)
        assert not hit.found, f"{fn.__name__} 不应在横盘上检出形态"


def test_detectors_handle_random_walk():
    """随机游走不应大量误报 (假阳性控制)。"""
    import random
    random.seed(42)
    c = [100.0]
    for _ in range(120):
        c.append(c[-1] * (1 + random.uniform(-0.03, 0.03)))
    h, l = synth.with_shadow(c)
    hits = 0
    for fn, kw in [
        (detect_double, {"key": DOUBLE_BOTTOM}),
        (detect_double, {"key": DOUBLE_TOP}),
        (detect_head_shoulder, {"key": HEAD_SHOULDER_BOTTOM}),
        (detect_triple, {"key": TRIPLE_BOTTOM}),
    ]:
        if fn(c, h, l, [], [], **kw).found:
            hits += 1
    assert hits == 0, f"无枢轴点输入时不应检出任何形态 (误报 {hits} 个)"

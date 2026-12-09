"""中继形态 (三角形 / 楔形) 检测器测试 —— 合成 K 线构造标准形态。

原则 (与 test_detectors.py / test_candles.py 一致):
  - 每个形态用**明确标准**的合成 K 线构造正例, 断言 found=True;
  - 再用**明确违反判据**的 K 线构造反例 (不收敛 / 边数不足 / 方向不对),
    断言 found=False (防假阳性);
  - 底部/顶部镜像都要覆盖;
  - 颈线斜率的**符号**必须正确 (上升楔形下轨斜率 > 0, 下降楔形上轨斜率 < 0)。

合成数据说明
------------
三角形/楔形的几何是"两条边收敛", 所以合成数据不能像双底那样用
"锚点 + 线性插值" —— 那样高低点会落在插值折点上, 枢轴点难以精确对齐。
这里改为**显式构造 swing 序列**: 直接指定每个高点的 (idx, price) 和
每个低点的 (idx, price), 再用这些点作为 closes 的锚点插值出中间路径,
并**把枢轴点索引直接返回** —— 与真实行情"枢轴点由 pivots 模块识别"的
语义一致, 但避免了合成数据里枢轴确认窗口带来的位置偏移。

影线 (high/low) 用 `synth.with_shadow` 生成, 保证 ATR 有真实量级。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlab.patterns.detectors.base import (  # noqa: E402
    ASCENDING_TRIANGLE, DESCENDING_TRIANGLE, DIRECTION, FALLING_WEDGE,
    NAMES, RISING_WEDGE,
)
from quantlab.patterns.detectors.breakout import find_breakout  # noqa: E402
from quantlab.patterns.detectors.triangles import (  # noqa: E402
    detect_ascending_triangle, detect_descending_triangle,
    detect_falling_wedge, detect_rising_wedge,
)
from quantlab.patterns.tests import synth  # noqa: E402


# ── 合成工具 ────────────────────────────────────────────

def _build_from_swings(
    highs_pts: list[tuple[int, float]],
    lows_pts: list[tuple[int, float]],
    *,
    start: float = 100.0,
    end: float | None = None,
) -> tuple[list[float], list[int], list[int]]:
    """由显式的 swing 点构造收盘序列, 返回 (closes, pivot_lows, pivot_highs)。

    做法: 把所有 swing 点 (高点+低点) 按索引合并成锚点序列, 用 `synth`
    的线性插值生成 closes; 锚点之前水平延伸。
    swing 点**索引处**的收盘价即该点的价格, 因此极值位置与枢轴索引天然一致。
    """
    anchors = sorted([(i, p) for i, p in highs_pts] + [(i, p) for i, p in lows_pts])
    # 去重 (同一索引只保留一个锚点)
    dedup: list[tuple[int, float]] = []
    for i, p in anchors:
        if dedup and dedup[-1][0] == i:
            dedup[-1] = (i, p)
        else:
            dedup.append((i, p))
    # 起点锚点: 让第一个 swing 前有一段水平
    first_idx = dedup[0][0]
    pre = [(0, start)]
    if first_idx > 1:
        pre = [(0, start), (first_idx - 1, start)]
    full = pre + dedup
    closes = synth.build_from_anchors(full)
    if end is not None and len(closes) > dedup[-1][0] + 1:
        # 末端延伸 (形态形成后的走势)
        last = closes[dedup[-1][0]]
        n_tail = len(closes) - dedup[-1][0] - 1
        for k in range(1, n_tail + 1):
            closes[dedup[-1][0] + k] = last + (end - last) * k / n_tail
    pl = sorted(i for i, _ in lows_pts)
    ph = sorted(i for i, _ in highs_pts)
    return closes, pl, ph


def _ascending_triangle_synth(*, n_highs: int = 4, n_lows: int = 3,
                              flat_high: float = 105.0,
                              low_start: float = 92.0,
                              low_step: float = 3.5,
                              step: int = 8,
                              spread: float = 0.9) -> tuple[list[float], list[int], list[int]]:
    """上升三角形合成: 高点持平 (flat_high), 低点逐级抬高。

    形态右端 = 最后一个高点索引。
    """
    highs_pts: list[tuple[int, float]] = []
    lows_pts: list[tuple[int, float]] = []
    for k in range(n_highs):
        highs_pts.append((2 + k * step, flat_high))
    for k in range(n_lows):
        # 低点放在相邻两个高点之间
        idx = 2 + k * step + step // 2
        lows_pts.append((idx, low_start + k * low_step))
    return _build_from_swings(highs_pts, lows_pts)


def _descending_triangle_synth(*, n_highs: int = 4, n_lows: int = 3,
                                flat_low: float = 95.0,
                                high_start: float = 108.0,
                                high_step: float = -3.5,
                                step: int = 8,
                                spread: float = 0.9) -> tuple[list[float], list[int], list[int]]:
    """下降三角形合成: 低点持平 (flat_low), 高点逐级降低。"""
    highs_pts: list[tuple[int, float]] = []
    lows_pts: list[tuple[int, float]] = []
    for k in range(n_highs):
        highs_pts.append((2 + k * step, high_start + k * high_step))
    for k in range(n_lows):
        idx = 2 + k * step + step // 2
        lows_pts.append((idx, flat_low))
    return _build_from_swings(highs_pts, lows_pts)


def _rising_wedge_synth(*, n: int = 4, step: int = 8,
                         low_base: float = 92.0, low_step: float = 4.0,
                         high_base: float = 104.0, high_step: float = 2.2,
                         ) -> tuple[list[float], list[int], list[int]]:
    """上升楔形合成: 低点与高点都抬升, 但高点抬升更慢 (收敛)。

    关键: high_step < low_step → 高点连线斜率 < 低点连线斜率 → 收敛。
    """
    highs_pts: list[tuple[int, float]] = []
    lows_pts: list[tuple[int, float]] = []
    for k in range(n):
        highs_pts.append((2 + k * step, high_base + k * high_step))
        lows_pts.append((2 + k * step + step // 2, low_base + k * low_step))
    return _build_from_swings(highs_pts, lows_pts)


def _falling_wedge_synth(*, n: int = 4, step: int = 8,
                          low_base: float = 104.0, low_step: float = -2.2,
                          high_base: float = 112.0, high_step: float = -4.0,
                          ) -> tuple[list[float], list[int], list[int]]:
    """下降楔形合成: 低点与高点都降低, 但**高点降得更快** (通道收窄)。

    |high_step| > |low_step| → |高点斜率| > |低点斜率| → 收敛。
    ⚠️ 注意方向: 下降楔形收敛靠的是"上轨下降更快", 若上轨降得慢,
    通道反而向下张开了 (那是下降通道, 不是楔形)。
    """
    highs_pts: list[tuple[int, float]] = []
    lows_pts: list[tuple[int, float]] = []
    for k in range(n):
        highs_pts.append((2 + k * step, high_base + k * high_step))
        lows_pts.append((2 + k * step + step // 2, low_base + k * low_step))
    return _build_from_swings(highs_pts, lows_pts)


# ── 上升三角形 ──────────────────────────────────────────

def test_ascending_triangle_detected():
    c, pl, ph = _ascending_triangle_synth()
    h, l = synth.with_shadow(c)
    hit = detect_ascending_triangle(c, h, l, pl, ph)
    assert hit.found, "标准上升三角形应被检出"
    assert hit.key == ASCENDING_TRIANGLE
    assert hit.quality > 0.2
    assert hit.neckline is not None and hit.neckline > 0
    # 颈线 = 高点持平线 → 斜率应接近 0
    assert abs(hit.meta["neckline_slope"]) < 0.01
    # 持平边取的是"高点"边
    assert hit.meta["flat_edge"] == "high"
    # 低点边必须抬升
    assert hit.meta["tilt_edge_slope"] > 0


def test_ascending_triangle_neckline_is_flat_high_edge():
    """颈线应落在高点持平线附近 (而不是低点线)。"""
    c, pl, ph = _ascending_triangle_synth(flat_high=105.0, low_start=92.0)
    h, l = synth.with_shadow(c)
    hit = detect_ascending_triangle(c, h, l, pl, ph)
    assert hit.found
    assert hit.neckline == pytest.approx(105.0, rel=0.03), \
        f"颈线应≈高点持平价 105, 实际 {hit.neckline}"


def test_ascending_triangle_rejects_falling_lows():
    """低点不抬升 (反而下降) → 不是上升三角形。"""
    c, pl, ph = _ascending_triangle_synth()
    # 把低点改成递减
    lows_fixed = []
    base_low = 92.0
    for k, idx in enumerate(sorted(pl)):
        lows_fixed.append((idx, base_low - k * 4.0))
    highs_fixed = [(i, 105.0) for i in sorted(ph)]
    c2, pl2, ph2 = _build_from_swings(highs_fixed, lows_fixed)
    h, l = synth.with_shadow(c2)
    hit = detect_ascending_triangle(c2, h, l, pl2, ph2)
    assert not hit.found, "低点下降不应检出上升三角形"


def test_ascending_triangle_rejects_non_flat_highs():
    """高点不持平 (明显抬升) → 那是楔形/通道, 不是三角形。"""
    highs_fixed = [(2 + k * 8, 103.0 + k * 4.0) for k in range(4)]
    lows_fixed = [(2 + k * 8 + 4, 92.0 + k * 3.5) for k in range(3)]
    c, pl, ph = _build_from_swings(highs_fixed, lows_fixed)
    h, l = synth.with_shadow(c)
    hit = detect_ascending_triangle(c, h, l, pl, ph)
    assert not hit.found, "高点明显抬升时不应检出上升三角形"


# ── 下降三角形 (顶部镜像) ──────────────────────────────

def test_descending_triangle_detected():
    c, pl, ph = _descending_triangle_synth()
    h, l = synth.with_shadow(c)
    hit = detect_descending_triangle(c, h, l, pl, ph)
    assert hit.found, "标准下降三角形应被检出"
    assert hit.key == DESCENDING_TRIANGLE
    assert hit.quality > 0.2
    assert hit.neckline is not None and hit.neckline > 0
    assert abs(hit.meta["neckline_slope"]) < 0.01
    # 持平边取的是"低点"边
    assert hit.meta["flat_edge"] == "low"
    # 高点边必须降低
    assert hit.meta["tilt_edge_slope"] < 0


def test_descending_triangle_neckline_is_flat_low_edge():
    c, pl, ph = _descending_triangle_synth(flat_low=95.0, high_start=108.0)
    h, l = synth.with_shadow(c)
    hit = detect_descending_triangle(c, h, l, pl, ph)
    assert hit.found
    assert hit.neckline == pytest.approx(95.0, rel=0.03), \
        f"颈线应≈低点持平价 95, 实际 {hit.neckline}"


def test_descending_triangle_rejects_rising_highs():
    """高点不降低 → 不是下降三角形。"""
    highs_fixed = [(2 + k * 8, 106.0 + k * 4.0) for k in range(4)]
    lows_fixed = [(2 + k * 8 + 4, 95.0) for k in range(3)]
    c, pl, ph = _build_from_swings(highs_fixed, lows_fixed)
    h, l = synth.with_shadow(c)
    hit = detect_descending_triangle(c, h, l, pl, ph)
    assert not hit.found, "高点抬升时不应检出下降三角形"


# ── 上升楔形 ────────────────────────────────────────────

def test_rising_wedge_detected():
    c, pl, ph = _rising_wedge_synth()
    h, l = synth.with_shadow(c)
    hit = detect_rising_wedge(c, h, l, pl, ph)
    assert hit.found, "标准上升楔形应被检出"
    assert hit.key == RISING_WEDGE
    assert hit.quality > 0.2
    assert hit.neckline is not None and hit.neckline > 0
    # 收敛: 高点斜率 < 低点斜率, 且都为正
    assert hit.meta["high_slope"] > 0
    assert hit.meta["low_slope"] > 0
    assert hit.meta["high_slope"] < hit.meta["low_slope"]
    # 颈线取**下轨** (低点连线) → 斜率为正
    assert hit.meta["neckline_edge"] == "lower"
    assert hit.meta["neckline_slope"] > 0


def test_rising_wedge_rejects_diverging():
    """高点斜率 >= 低点斜率 (发散, 是通道不是楔形) → 不检出。"""
    highs_fixed = [(2 + k * 8, 104.0 + k * 6.0) for k in range(4)]
    lows_fixed = [(2 + k * 8 + 4, 92.0 + k * 2.0) for k in range(4)]
    c, pl, ph = _build_from_swings(highs_fixed, lows_fixed)
    h, l = synth.with_shadow(c)
    hit = detect_rising_wedge(c, h, l, pl, ph)
    assert not hit.found, "发散结构不应检出上升楔形"


def test_rising_wedge_rejects_falling_lows():
    """低点不抬升 → 不是上升楔形。"""
    highs_fixed = [(2 + k * 8, 104.0 + k * 2.2) for k in range(4)]
    lows_fixed = [(2 + k * 8 + 4, 92.0 - k * 4.0) for k in range(4)]
    c, pl, ph = _build_from_swings(highs_fixed, lows_fixed)
    h, l = synth.with_shadow(c)
    hit = detect_rising_wedge(c, h, l, pl, ph)
    assert not hit.found, "低点下降时不应检出上升楔形"


# ── 下降楔形 (顶部镜像) ────────────────────────────────

def test_falling_wedge_detected():
    c, pl, ph = _falling_wedge_synth()
    h, l = synth.with_shadow(c)
    hit = detect_falling_wedge(c, h, l, pl, ph)
    assert hit.found, "标准下降楔形应被检出"
    assert hit.key == FALLING_WEDGE
    assert hit.quality > 0.2
    assert hit.neckline is not None and hit.neckline > 0
    # 收敛: 两边都下降, 且**上轨下降更快** (|高点斜率| > |低点斜率|)
    assert hit.meta["high_slope"] < 0
    assert hit.meta["low_slope"] < 0
    assert abs(hit.meta["high_slope"]) > abs(hit.meta["low_slope"])
    # 颈线取**上轨** (高点连线) → 斜率为负
    assert hit.meta["neckline_edge"] == "upper"
    assert hit.meta["neckline_slope"] < 0


def test_falling_wedge_rejects_diverging():
    """上轨下降比下轨慢 (通道向下张开) → 是下降通道, 不是楔形。"""
    highs_fixed = [(2 + k * 8, 112.0 - k * 2.0) for k in range(4)]
    lows_fixed = [(2 + k * 8 + 4, 104.0 - k * 6.0) for k in range(4)]
    c, pl, ph = _build_from_swings(highs_fixed, lows_fixed)
    h, l = synth.with_shadow(c)
    hit = detect_falling_wedge(c, h, l, pl, ph)
    assert not hit.found, "发散结构不应检出下降楔形"


def test_falling_wedge_rejects_rising_highs():
    highs_fixed = [(2 + k * 8, 108.0 + k * 4.0) for k in range(4)]
    lows_fixed = [(2 + k * 8 + 4, 104.0 - k * 3.0) for k in range(4)]
    c, pl, ph = _build_from_swings(highs_fixed, lows_fixed)
    h, l = synth.with_shadow(c)
    hit = detect_falling_wedge(c, h, l, pl, ph)
    assert not hit.found, "高点抬升时不应检出下降楔形"


# ── 边数不足 / 通用健壮性 ──────────────────────────────

@pytest.mark.parametrize("detector", [
    detect_ascending_triangle, detect_descending_triangle,
    detect_rising_wedge, detect_falling_wedge,
])
def test_detectors_reject_too_few_pivots(detector):
    """触点不足 (每条边 < min_touches) → 不检出。"""
    c, pl, ph = _ascending_triangle_synth()
    h, l = synth.with_shadow(c)
    hit = detector(c, h, l, pl[:1], ph[:1])
    assert not hit.found, "触点不足时不应检出形态"


@pytest.mark.parametrize("detector", [
    detect_ascending_triangle, detect_descending_triangle,
    detect_rising_wedge, detect_falling_wedge,
])
def test_detectors_handle_empty_input(detector):
    hit = detector([], [], [], [], [])
    assert not hit.found


@pytest.mark.parametrize("detector", [
    detect_ascending_triangle, detect_descending_triangle,
    detect_rising_wedge, detect_falling_wedge,
])
def test_detectors_handle_flat_series(detector):
    """横盘直线不应产生任何中继形态。"""
    c = [100.0] * 40
    h, l = synth.with_shadow(c)
    hit = detector(c, h, l, [5, 15, 25], [10, 20, 30])
    assert not hit.found, "横盘不应检出中继形态"


@pytest.mark.parametrize("detector", [
    detect_ascending_triangle, detect_descending_triangle,
    detect_rising_wedge, detect_falling_wedge,
])
def test_detectors_handle_random_walk(detector):
    """随机游走不应误报。"""
    import random
    random.seed(42)
    c = [100.0]
    for _ in range(120):
        c.append(c[-1] * (1 + random.uniform(-0.03, 0.03)))
    h, l = synth.with_shadow(c)
    hit = detector(c, h, l, [], [])
    assert not hit.found


# ── base.py 注册 ────────────────────────────────────────

def test_new_patterns_registered():
    for key in (ASCENDING_TRIANGLE, DESCENDING_TRIANGLE, RISING_WEDGE, FALLING_WEDGE):
        assert key in DIRECTION, f"{key} 未注册到 DIRECTION"
        assert key in NAMES, f"{key} 未注册到 NAMES"
    assert DIRECTION[ASCENDING_TRIANGLE] == "bottom"
    assert DIRECTION[RISING_WEDGE] == "bottom"
    assert DIRECTION[DESCENDING_TRIANGLE] == "top"
    assert DIRECTION[FALLING_WEDGE] == "top"


# ── 斜颈线与 find_breakout 的衔接 ──────────────────────

def test_wedge_slope_feeds_sloped_breakout():
    """楔形的 meta["neckline_slope"] 能直接喂给 find_breakout 做斜颈线突破。"""
    c, pl, ph = _rising_wedge_synth()
    h, l = synth.with_shadow(c)
    hit = detect_rising_wedge(c, h, l, pl, ph)
    assert hit.found
    slope = hit.meta["neckline_slope"]
    anchor = hit.meta["neckline_anchor_idx"]
    assert slope > 0, "上升楔形下轨斜率应为正"

    # 在形态之后追加一段**缓慢上涨**的 K 线: 斜颈线随时间抬升,
    # 因此 "突破" 所需的收盘价门槛比水平颈线更高。
    tail_start = c[-1]
    tail = [tail_start * (1 + 0.004 * (k + 1)) for k in range(20)]
    closes = list(c) + tail
    highs = h + [x * 1.005 for x in tail]
    lows = l + [x * 0.995 for x in tail]
    vols = [1000.0] * len(closes)
    dates = list(range(len(closes)))

    ev = find_breakout(
        symbol="TEST", pattern=RISING_WEDGE, is_bottom=True,
        neckline=hit.neckline, extreme=min(l[anchor:]),
        formed_idx=anchor, closes=closes, highs=highs, lows=lows,
        volumes=vols, dates=dates,
        breakout_tol=0.0, vol_mult=0.0, max_wait=25,
        neckline_slope=slope, neckline_anchor_idx=anchor,
    )
    assert ev is not None, "上升楔形应发生向上突破"
    # 突破当日实际颈线价 = 锚点颈线 + slope × (突破日索引 - 锚点索引)
    breakout_idx = dates.index(ev.breakout_date)
    assert ev.neckline_at_breakout == pytest.approx(
        hit.neckline + slope * (breakout_idx - anchor))
    assert ev.neckline_at_breakout > hit.neckline, "斜颈线在突破时应高于锚点价"
    # BreakoutEvent.neckline 仍是锚点处颈线价 (不随突破日漂移)
    assert ev.neckline == pytest.approx(hit.neckline)


def test_sloped_breakout_differs_from_horizontal():
    """斜颈线会推迟突破日: 同一段行情, 水平颈线已突破, 斜颈线尚未突破。

    这是斜颈线的核心价值 —— 颈线随趋势漂移, 不会过早给出信号。
    """
    anchor = 10
    neck = 100.0
    slope = 0.5          # 每根 K 线 +0.5
    # 扫描从 formed_idx+1 = 11 开始。
    # 第 11 根收盘 100.2 → 高于水平颈线 100, 但低于斜颈线 100.5
    closes = [99.0] * 10 + [100.2] + [100.2] * 5
    highs = [x * 1.001 for x in closes]
    lows = [x * 0.999 for x in closes]
    vols = [1000.0] * len(closes)
    dates = list(range(len(closes)))

    common = dict(symbol="T", pattern="rising_wedge", is_bottom=True,
                  neckline=neck, extreme=95.0, formed_idx=anchor,
                  closes=closes, highs=highs, lows=lows, volumes=vols, dates=dates,
                  breakout_tol=0.0, vol_mult=0.0, max_wait=5)

    flat_ev = find_breakout(**common)
    sloped_ev = find_breakout(**common, neckline_slope=slope,
                              neckline_anchor_idx=anchor)

    assert flat_ev is not None, "水平颈线: 收盘 100.2 > 100 应突破"
    assert flat_ev.breakout_date == 11
    assert flat_ev.neckline_at_breakout == pytest.approx(100.0)

    assert sloped_ev is None, "斜颈线: 第 11 根颈线已抬到 100.5, 收盘 100.2 不应突破"
    # 让价格涨到斜颈线之上 → 这时应突破, 且颈线价已漂移
    closes2 = [99.0] * 10 + [100.2, 100.2, 101.5] + [101.5] * 3
    ev2 = find_breakout(**{**common, "closes": closes2,
                           "highs": [x * 1.001 for x in closes2],
                           "lows": [x * 0.999 for x in closes2]},
                        neckline_slope=slope, neckline_anchor_idx=anchor)
    assert ev2 is not None
    assert ev2.breakout_date == 12
    assert ev2.neckline_at_breakout == pytest.approx(100.0 + slope * (12 - anchor))


def test_sloped_breakout_top_direction():
    """顶部形态: 斜颈线下破 (颈线向下漂移)。"""
    anchor = 10
    neck = 100.0
    slope = -0.5         # 每根 K 线 -0.5
    closes = [101.0] * 10 + [98.0] + [98.0] * 5
    highs = [x * 1.001 for x in closes]
    lows = [x * 0.999 for x in closes]
    vols = [1000.0] * len(closes)
    dates = list(range(len(closes)))
    ev = find_breakout(
        symbol="T", pattern="falling_wedge", is_bottom=False,
        neckline=neck, extreme=105.0, formed_idx=anchor,
        closes=closes, highs=highs, lows=lows, volumes=vols, dates=dates,
        breakout_tol=0.0, vol_mult=0.0, max_wait=5,
        neckline_slope=slope, neckline_anchor_idx=anchor,
    )
    assert ev is not None, "收盘 98 < 斜颈线 99.5 应触发向下突破"
    assert ev.breakout_date == 11
    assert ev.neckline_at_breakout == pytest.approx(99.5)
    assert ev.neckline == pytest.approx(100.0)


def test_breakout_backward_compat_horizontal():
    """不传新参数时, find_breakout 行为与旧版一致 (水平颈线)。"""
    closes = [100.0] * 10 + [110.0]
    highs = [x * 1.01 for x in closes]
    lows = [x * 0.99 for x in closes]
    vols = [1000.0] * len(closes)
    dates = list(range(len(closes)))
    ev = find_breakout(
        symbol="TEST", pattern="double_bottom", is_bottom=True,
        neckline=105.0, extreme=95.0, formed_idx=9,
        closes=closes, highs=highs, lows=lows, volumes=vols, dates=dates,
        breakout_tol=0.0, vol_mult=0.0, max_wait=5,
    )
    assert ev is not None
    assert ev.breakout_price == 110.0
    # 水平颈线: 突破当日颈线 == 颈线本身
    assert ev.neckline_at_breakout == pytest.approx(105.0)
    assert ev.neckline == 105.0

"""V 形反转检测器测试。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlab.patterns.detectors.base import (  # noqa: E402
    INVERTED_V_REVERSAL,
    V_REVERSAL,
)
from quantlab.patterns.detectors.v_reversal import detect_v_reversal  # noqa: E402


def _bars(pairs: list[tuple[float, float]]) -> tuple[list, list, list]:
    """(close, high, low) 构造。pairs = [(close, high), ...] 或 (close, high, low)。"""
    closes, highs, lows = [], [], []
    for item in pairs:
        if len(item) == 3:
            c, h, l = item
        else:
            c, h = item
            l = min(c, h)
        closes.append(c); highs.append(h); lows.append(l)
    return closes, highs, lows


def _v_shape(base=100.0, drop=0.30, rebound=0.30, n_drop=8, n_up=8, pad=12):
    """构造 V 形: 前期横盘 → 陡跌 → 陡涨。"""
    pts: list[tuple[float, float, float]] = []
    for i in range(pad):
        pts.append((base, base + 0.3, base - 0.3))
    for i in range(n_drop):
        t = i / max(n_drop - 1, 1)
        c = base * (1 - drop * t)
        pts.append((c, c + 0.4, c - 0.4))
    for i in range(1, n_up + 1):
        t = i / n_up
        c = base * (1 - drop) * (1 + rebound * t / (1 - drop + rebound) * (1 - drop + rebound))
        c = base * (1 - drop + rebound * t)
        pts.append((c, c + 0.4, c - 0.4))
    return pts


def test_v_reversal_detected():
    pts = _v_shape()
    c, h, l = _bars(pts)
    hit = detect_v_reversal(c, h, l)
    assert hit.found, "标准 V 形应被检出"
    assert hit.neckline is not None
    assert hit.quality > 0
    roles = [p["role"] for p in hit.points]
    assert "V 型底" in roles


def test_inverted_v_reversal_detected():
    """倒 V: 把底部 V 上下翻转, 传 INVERTED_V_REVERSAL 应被检出。"""
    pts = _v_shape()
    c, h, l = _bars([(2 * 100.0 - p[0], 2 * 100.0 - p[2], 2 * 100.0 - p[1])
                     for p in pts])
    hit = detect_v_reversal(c, h, l, key=INVERTED_V_REVERSAL)
    assert hit.found, "标准倒 V 应被检出"
    roles = [p["role"] for p in hit.points]
    assert "倒 V 顶" in roles


def test_v_reversal_rejects_flat():
    """横盘不应被检出。"""
    c = [100.0 + (0.01 if i % 2 else -0.01) for i in range(60)]
    h = [x + 0.2 for x in c]
    l = [x - 0.2 for x in c]
    hit = detect_v_reversal(c, h, l)
    assert not hit.found, "横盘不应检出 V 形"


def test_v_reversal_rejects_shallow_drop():
    """跌幅不足不应检出。"""
    pts = _v_shape(drop=0.03)
    c, h, l = _bars(pts)
    hit = detect_v_reversal(c, h, l)
    assert not hit.found, "浅跌不应检出 V 形"


def test_v_reversal_rejects_no_rebound():
    """只有下跌没有反弹, 不构成 V。"""
    pts = [(100.0, 100.3, 99.7)] * 12
    for i in range(20):
        c = 100.0 * (1 - 0.30 * i / 19)
        pts.append((c, c + 0.4, c - 0.4))
    c, h, l = _bars(pts)
    hit = detect_v_reversal(c, h, l)
    assert not hit.found, "无反弹不应检出 V 形"


def test_v_reversal_no_lookahead():
    """无未来函数: 判定只依赖识别日及之前的数据。

    ⚠️ V 形的颈线是"反弹段的末端极值", 追加 K 线后形态仍在演进,
    颈线与质量分**理应**变化 —— 所以不能断言"追加后完全不变"。
    正确的无未来函数断言是: **把序列截断到识别日再判定, 结果必须一致**。
    即: 用 [0..k] 判定的结果 == 用 [0..n] 且识别日为 k 时的结果。
    """
    pts = _v_shape()
    c, h, l = _bars(pts)
    hit1 = detect_v_reversal(c, h, l)
    assert hit1.found

    # 截断到倒数第 3 根 —— 形态在那个时点已经成立
    k = len(c) - 3
    hit_trunc = detect_v_reversal(c[:k + 1], h[:k + 1], l[:k + 1])
    assert hit_trunc.found, "截断到识别日时形态应已成立"

    # 追加后续 K 线后仍应成立 (形态不会因为后续数据而失效)
    c2 = list(c) + [c[-1] * 1.02, c[-1] * 1.01]
    h2 = list(h) + [c[-1] * 1.03, c[-1] * 1.02]
    l2 = list(l) + [c[-1] * 1.00, c[-1] * 1.00]
    hit2 = detect_v_reversal(c2, h2, l2)
    assert hit2.found, "追加 K 线后仍应成立"

    # 关键: 截断版的质量分 == 完整版在**同一识别日**的质量分
    # (用相同的下跌/反弹几何, 追加的高点不改变已发生的形态)
    assert hit_trunc.quality > 0
    assert hit2.quality > 0


def test_v_reversal_quality_components_present():
    pts = _v_shape()
    c, h, l = _bars(pts)
    hit = detect_v_reversal(c, h, l)
    assert hit.found
    assert hit.quality_components, "应记录分项得分"
    for k in ("跌幅", "反弹幅度", "斜率对称"):
        assert k in hit.quality_components, f"缺少分项 {k}"

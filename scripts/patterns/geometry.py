"""几何工具 —— 经典形态判定的数学基元。

涵盖:
  - 直线拟合 (颈线/趋势线): 斜率、截距、R²
  - 三点对称性 (等腰形态: 头肩)
  - 圆弧拟合优度 (杯身/圆弧底)
  - 深度/宽度/持续时间等形态度量
  - 价格位置投影 (颈线处的预期价)

所有函数只做纯计算, 不涉及数据读取, 便于单元测试。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    """拟合直线: y = slope * x + intercept"""
    slope: float
    intercept: float
    r2: float

    def at(self, x: float) -> float:
        return self.slope * x + self.intercept

    def value_at_index(self, idx: int, x0: int) -> float:
        """用序列索引求值 (x0 = 第一个点在该序列中的位置)。"""
        return self.at(x - x0) if False else self.slope * idx + self.intercept


def fit_line(xs: list[float], ys: list[float]) -> Line:
    """最小二乘拟合直线。样本不足或退化时返回 slope=0, r2=0。"""
    n = len(xs)
    if n < 2 or n != len(ys):
        return Line(0.0, ys[0] if ys else 0.0, 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 1e-12:
        return Line(0.0, my, 0.0)
    slope = sxy / sxx
    intercept = my - slope * mx
    # R²
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return Line(slope, intercept, max(0.0, r2))


def line_from_points(p1: tuple[float, float], p2: tuple[float, float]) -> Line:
    """两点确定直线。"""
    (x1, y1), (x2, y2) = p1, p2
    slope = (y2 - y1) / (x2 - x1) if abs(x2 - x1) > 1e-12 else 0.0
    return Line(slope, y1 - slope * x1, 1.0)


def symmetry_ratio(a: float, b: float, c: float) -> float:
    """三点对称性: 中点 b 是否接近 a、c 的中点。返回 1.0=完全对称, 0=完全不对称。

    用于头肩形态: 两肩高度接近 → 取 max(shoulder1,shoulder2) 与 min 的比值。
    """
    if a == 0 or c == 0:
        return 0.0
    mid = (a + c) / 2.0
    denom = max(abs(a), abs(c)) or 1e-9
    return max(0.0, 1.0 - abs(b - mid) / denom)


def depth_pct(high: float, low: float) -> float:
    """深度百分比 = (high - low) / high"""
    if high <= 0:
        return 0.0
    return (high - low) / high


def width_bars(indices: list[int]) -> int:
    """形态宽度 (首尾索引差)。"""
    return (max(indices) - min(indices)) if len(indices) >= 2 else 0


def time_symmetry_ratio(left_span: int, right_span: int) -> float:
    """时间对称性: 左右两段时间是否接近。1.0=完全对称。"""
    if left_span <= 0 or right_span <= 0:
        return 0.0
    lo, hi = min(left_span, right_span), max(left_span, right_span)
    return lo / hi if hi > 0 else 0.0


def arc_fit_quality(xs: list[float], ys: list[float]) -> float:
    """圆弧拟合优度 (0~1): 用二次曲线拟合 (y = a x² + b x + c), 返回 R²。

    杯身/圆弧底应当是 U 形 (a > 0), 因此额外要求 a > 0, 否则优度打折。
    """
    n = len(xs)
    if n < 5:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    # 正规方程 (设计矩阵列为 [dx², dx, 1]):
    #   [Σdx4 Σdx3 Σdx2] [a]   [Σdx2·y]
    #   [Σdx3 Σdx2 Σdx ] [b] = [Σdx ·y]
    #   [Σdx2 Σdx  Σ1  ] [c]   [Σy    ]
    s = [0.0] * 6
    t = [0.0] * 3
    for x, y in zip(xs, ys):
        dx = x - mx
        s[0] += dx ** 4
        s[1] += dx ** 3
        s[2] += dx ** 2
        s[3] += dx
        s[4] += 1.0
        s[5] += dx ** 2          # Σdx² 再用一次 (布局方便)
        t[0] += dx ** 2 * y
        t[1] += dx * y
        t[2] += y
    # 组装 3x3 矩阵
    mat = [
        [s[0], s[1], s[2], t[0]],
        [s[1], s[2], s[3], t[1]],
        [s[2], s[3], s[4], t[2]],
    ]
    m = mat
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(m[r][i]))
        if abs(m[piv][i]) < 1e-12:
            return 0.0
        m[i], m[piv] = m[piv], m[i]
        for r in range(3):
            if r == i:
                continue
            f = m[r][i] / m[i][i]
            for c in range(i, 4):
                m[r][c] -= f * m[i][c]
    a, b, c = (m[i][3] / m[i][i] for i in range(3))
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = 0.0
    for x, y in zip(xs, ys):
        pred = a * (x - mx) ** 2 + b * (x - mx) + c
        ss_res += (y - pred) ** 2
    if ss_tot <= 1e-12:
        return 0.0
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    # 必须开口朝上 (U 形)
    if a <= 0:
        r2 *= 0.3
    return r2


def volume_profile_score(volumes: list[float], prices: list[float]) -> float:
    """量价配合度 (0~1): 低位缩量、高位放量 的理想吸筹形态。

    做法: 把成交量按价格位置分成低/中/高三段,
    理想形态 = 低位段量能萎缩(相对中段) 且 高位段量能温和放大。
    返回 0~1 的评分。
    """
    n = len(volumes)
    if n < 6:
        return 0.0
    lo_p = min(prices)
    hi_p = max(prices)
    if hi_p <= lo_p:
        return 0.0
    low_v, mid_v, high_v = [], [], []
    for v, p in zip(volumes, prices):
        pos = (p - lo_p) / (hi_p - lo_p)
        if pos < 0.34:
            low_v.append(v)
        elif pos < 0.67:
            mid_v.append(v)
        else:
            high_v.append(v)
    if not low_v or not mid_v or not high_v:
        return 0.0
    lm = sum(low_v) / len(low_v)
    mm = sum(mid_v) / len(mid_v)
    hm = sum(high_v) / len(high_v)
    if mm <= 0:
        return 0.0
    shrink = max(0.0, min(1.0, 1.0 - lm / mm))          # 低位缩量程度
    expand = max(0.0, min(1.0, (hm / mm) - 0.6) / 0.8)  # 高位放量程度 (不极端)
    return shrink * 0.6 + expand * 0.4


def measured_move_target(
    breakout_price: float, bottom: float, height: float, depth_ratio: float = 1.0
) -> float:
    """量度涨幅目标位 (形态高度投射)。仅用于评估与展示, 不进信号。"""
    return breakout_price + height * depth_ratio


def combine_quality(*parts: tuple[float, float]) -> float:
    """把多个 (得分, 权重) 合并为 0~1 的综合质量分。"""
    num = sum(s * w for s, w in parts)
    den = sum(w for _, w in parts)
    return max(0.0, min(1.0, num / den)) if den > 0 else 0.0


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    """除零保护。"""
    return a / b if abs(b) > 1e-12 else default


def true_range(high: float, low: float, prev_close: float) -> float:
    """真实波幅 TR = max(H-L, |H-PC|, |L-PC|)。"""
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def atr_series(highs: list[float], lows: list[float], closes: list[float],
               window: int = 15) -> list[float]:
    """ATR (平均真实波幅)。用于**尺度自适应**判据:
    "两底价差 < 4×ATR" 比固定百分比更能刻画形态的紧凑度。
    """
    n = len(closes)
    out = [0.0] * n
    if n == 0:
        return out
    trs = []
    for i in range(n):
        pc = closes[i - 1] if i > 0 else closes[i]
        trs.append(true_range(highs[i], lows[i], pc))
    for i in range(n):
        lo = max(0, i - window + 1)
        out[i] = sum(trs[lo:i + 1]) / (i - lo + 1)
    return out


def avg_bar_length(highs: list[float], lows: list[float], window: int = 60) -> float:
    """K线全幅 (High-Low) 的中位数, 作为形态尺度的基准。

    参考 stock-pattern 的做法: 形态各点之间的距离/高度用"平均K线长度"衡量,
    而不是用价格的百分比 —— 这样同一套阈值可以适配不同价位与波动率的标的。
    """
    n = len(highs)
    if n == 0:
        return 0.0
    lo = max(0, n - window)
    widths = sorted(highs[i] - lows[i] for i in range(lo, n))
    m = len(widths)
    if m == 0:
        return 0.0
    mid = m // 2
    return widths[mid] if m % 2 else (widths[mid - 1] + widths[mid]) / 2.0


def approx_equal(a: float, b: float, tol: float = 0.05) -> bool:
    """近似相等 (相对误差 <= tol)。"""
    base = max(abs(a), abs(b))
    return base <= 0 or abs(a - b) / base <= tol


def pct_change(a: float, b: float) -> float:
    """(a-b)/b, b 为基准。"""
    return safe_div(a - b, abs(b))

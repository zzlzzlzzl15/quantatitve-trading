"""三尊底 / 三重顶 形态识别。

几何本质
--------
三尊底: 三个近似等低的底, 中间两次反弹高点构成颈线。
三重顶: 三个近似等高的顶, 中间两次回撤低点构成颈线。

判定要点:
  - 三个极值点价格接近 (价差 <= price_tol, 默认 5%)
  - 中间的反弹/回撤幅度 >= min_rebound (默认 8%)
  - 三个点时间跨度合理, 且中间反弹点数量 >= 2
  - 颈线水平度可控
  - 形态期内颈线未被有效破坏
"""
from __future__ import annotations

from .base import (
    TRIPLE_BOTTOM, TRIPLE_TOP, PatternHit, score_inverse, score_similarity,
)
from .. import geometry as G


def detect_triple(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = TRIPLE_BOTTOM,
    price_tol: float = 0.05,
    min_rebound: float = 0.08,
    min_span: int = 15,
    max_span: int = 250,
    max_neckline_slope: float = 0.012,   # 颈线相对斜率上限
    min_gap: int = 5,
    max_age_bars: int = 15,
    atr_now: float | None = None,
) -> PatternHit:
    """识别三尊底/三重顶。"""
    hit = PatternHit(key=key)
    is_bottom = key == TRIPLE_BOTTOM
    pivots = pivot_lows if is_bottom else pivot_highs
    if len(pivots) < 3:
        return hit

    best: PatternHit | None = None
    n = len(pivots)
    # pivots 按时间升序。取三个点 i1 < i2 < i3 (从最近的组合往前找)
    for a in range(n - 3, -1, -1):
        for b in range(a + 1, n - 1):
            for c in range(b + 1, n):
                i1, i2, i3 = pivots[a], pivots[b], pivots[c]
                span = i3 - i1
                if span < min_span:
                    continue
                if span > max_span:
                    break
                if len(closes) - 1 - i3 > max_age_bars:
                    continue
                if (i2 - i1) < min_gap or (i3 - i2) < min_gap:
                    continue

                v1 = lows[i1] if is_bottom else highs[i1]
                v2 = lows[i2] if is_bottom else highs[i2]
                v3 = lows[i3] if is_bottom else highs[i3]
                if v1 <= 0 or v2 <= 0 or v3 <= 0:
                    continue

                lo_v, hi_v = min(v1, v2, v3), max(v1, v2, v3)
                diff = (hi_v - lo_v) / hi_v
                if diff > price_tol:
                    continue

                # 中间的两个反向极值 (反弹高点 / 回撤低点)
                if is_bottom:
                    mid1 = [h for h in pivot_highs if i1 < h < i2]
                    mid2 = [h for h in pivot_highs if i2 < h < i3]
                    if not mid1 or not mid2:
                        continue
                    m1 = max(mid1, key=lambda h: highs[h])
                    m2 = max(mid2, key=lambda h: highs[h])
                    rebound = min((highs[m1] - hi_v) / hi_v, (highs[m2] - hi_v) / hi_v)
                    neck_val = max(highs[i1], highs[i3])
                    neck_pts = [(i1, highs[i1]), (i3, highs[i3])]
                    seg = lows[i1:i3 + 1]
                else:
                    mid1 = [l for l in pivot_lows if i1 < l < i2]
                    mid2 = [l for l in pivot_lows if i2 < l < i3]
                    if not mid1 or not mid2:
                        continue
                    m1 = min(mid1, key=lambda l: lows[l])
                    m2 = min(mid2, key=lambda l: lows[l])
                    rebound = min((lo_v - lows[m1]) / lo_v, (lo_v - lows[m2]) / lo_v)
                    neck_val = min(lows[i1], lows[i3])
                    neck_pts = [(i1, lows[i1]), (i3, lows[i3])]
                    seg = highs[i1:i3 + 1]
                if rebound < min_rebound:
                    continue

                line = G.line_from_points(neck_pts[0], neck_pts[1])
                rel_slope = abs(line.slope) / max(abs(neck_val), 1e-9)
                if rel_slope > max_neckline_slope:
                    continue

                # 形态未被破坏: 底部形态不能跌破底太多 (跌破 = 加速下跌, 形态失效);
                # 顶部形态不能冲过顶太多。颈线本身不是约束 (头/顶高于颈线是形态本身)。
                if is_bottom and min(seg) < lo_v * 0.95:
                    continue
                if not is_bottom and max(seg) > hi_v * 1.05:
                    continue
                # 三个极值点需构成"同一层": 顶部形态中最高的那个顶不能远离其它两个
                if not is_bottom:
                    top_spread = (hi_v - lo_v) / hi_v
                    if top_spread > price_tol:
                        continue

                q_price = score_inverse(diff, price_tol, 0.0)
                q_rebound = score_similarity(rebound, 0.40, min_rebound)
                q_slope = score_inverse(rel_slope, max_neckline_slope, 0.0)
                q_span = score_similarity(min(span, max_span), max_span, min_span)
                quality = G.combine_quality(
                    (q_price, 0.30), (q_rebound, 0.30), (q_slope, 0.20), (q_span, 0.20))

                cand = PatternHit(
                    key=key, found=True, quality=quality,
                    points=[
                        {"idx": i1, "price": v1, "role": "底1" if is_bottom else "顶1"},
                        {"idx": m1, "price": highs[m1] if is_bottom else lows[m1],
                         "role": "反弹1" if is_bottom else "回撤1"},
                        {"idx": i2, "price": v2, "role": "底2" if is_bottom else "顶2"},
                        {"idx": m2, "price": highs[m2] if is_bottom else lows[m2],
                         "role": "反弹2" if is_bottom else "回撤2"},
                        {"idx": i3, "price": v3, "role": "底3" if is_bottom else "顶3"},
                    ],
                    neckline=neck_val,
                    meta={
                        "price_diff": round(diff, 4),
                        "rebound": round(rebound, 4),
                        "span": span,
                        "neckline_slope": round(rel_slope, 6),
                    },
                )
                if best is None or cand.quality > best.quality:
                    best = cand
            if best is not None and best.quality > 0.95:
                break
        if best is not None and best.quality > 0.95:
            break
    return best or hit

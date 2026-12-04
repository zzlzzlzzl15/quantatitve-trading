"""头肩底 / 倒头肩(反马鞍) 形态识别。

几何本质
--------
头肩底: 三个谷峰结构 —— 左肩(高) → 头(最低) → 右肩(高), 两颈线低点构成颈线。
倒头肩: 镜像 —— 左肩(低) → 头(最高) → 右肩(低), 两颈线高点构成颈线。

判定五要素 (借鉴 zeta-zetra head_and_shoulders.py 的思路, 独立实现):
  1. **三峰次序**: 肩-头-肩, 时间上严格递增
  2. **头肩比例**: 头必须比两肩都"极端"(底形态头更低 / 顶形态头更高)
  3. **颈线斜率**: 拟合颈线的 |斜率| 必须小 (颈线基本水平)
  4. **两肩接近**: 两肩高度差小 (对称性)
  5. **时序结构**: 两个颈线点分列头部两侧, 且颈线点在时间上夹住头部

额外判据:
  - 头相对颈线的深度 >= min_depth (默认 8%)
  - 肩的时间对称性 (0.6~1.6 之间)
  - 颈线在形态期内未被有效跌破(底)/突破(顶)

无未来函数: 识别日 = 右肩(或颈线第二点)的 confirmed_at。
"""
from __future__ import annotations

from .base import (
    HEAD_SHOULDER_BOTTOM, INVERSE_HEAD_SHOULDER, PatternHit,
    score_inverse, score_similarity,
)
from .. import geometry as G


def detect_head_shoulder(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = HEAD_SHOULDER_BOTTOM,
    head_ratio: float = 1.0002,      # 头/肩 的比值门槛 (头必须更极端)
    max_neckline_slope: float = 0.012,   # 颈线相对斜率上限 (每根K线变动/颈线价)
    min_depth: float = 0.08,
    min_span: int = 15,
    max_span: int = 200,
    symmetry_tol: float = 0.25,      # 两肩高度差容忍
    time_sym_range: tuple[float, float] = (0.5, 2.0),
    max_age_bars: int = 15,
    atr_now: float | None = None,
) -> PatternHit:
    """识别头肩底/倒头肩。"""
    hit = PatternHit(key=key)
    is_bottom = key == HEAD_SHOULDER_BOTTOM
    # ── 形态学语义 (2026-12-04 修正) ──
    # 头肩底: 肩/头/肩是**三个低点** (头最低), 颈线连接中间的两个**反弹高点**。
    # 倒头肩: 肩/头/肩是**三个高点** (头最高), 颈线连接中间的两个**回落低点**。
    #
    # ⚠️ 旧实现把这两个列表接反了 (bottom 取 pivot_highs 当肩/头), 于是
    #    头肩底在真实行情里永远找不到"三个低点" —— 板块层 0 条事件。
    #    单元测试之所以能过, 是因为合成夹具按旧语义手工交换过两个列表
    #    (见 scripts/patterns/tests/synth.py 与 test_detectors.py)。
    #    这里改回教科书语义, 并同步修正夹具调用。
    peak_cands = pivot_lows if is_bottom else pivot_highs
    neck_cands = pivot_highs if is_bottom else pivot_lows

    if len(peak_cands) < 3 or len(neck_cands) < 2:
        return hit

    best: PatternHit | None = None
    n_peak = len(peak_cands)
    # peak_cands 按时间升序; 取 iL < iH < iR (肩-头-肩)
    for a in range(n_peak - 3, -1, -1):
        for b in range(a + 1, n_peak - 1):
            for c in range(b + 1, n_peak):
                iL, iH, iR = peak_cands[a], peak_cands[b], peak_cands[c]
                span = iR - iL
                if span < min_span:
                    continue
                if span > max_span:
                    break
                if len(closes) - 1 - iR > max_age_bars:
                    continue

                vL = highs[iL] if is_bottom else lows[iL]
                vH = highs[iH] if is_bottom else lows[iH]
                vR = highs[iR] if is_bottom else lows[iR]

                # 要素2: 头比两肩更极端
                if is_bottom:
                    if not (vH < vL * head_ratio and vH < vR * head_ratio):
                        continue
                else:
                    if not (vH > vL * head_ratio and vH > vR * head_ratio):
                        continue

                # 要素4: 两肩接近
                sym = G.symmetry_ratio(vL, (vL + vR) / 2.0, vR)
                if sym < (1.0 - symmetry_tol):
                    continue

                # 要素5: 找两个颈线点, 分列头部两侧
                # 颈线点优先取"肩与头之间"的低点; 若该区间没有枢轴点(下跌途中的小反弹
                # 未达枢轴阈值), 放宽到"头部之前/之后"的最近颈线点 —— 实际形态中
                # 颈线常常延伸到肩的外侧。
                left_neck = [x for x in neck_cands if iL < x < iH]
                if not left_neck:
                    left_neck = [x for x in neck_cands if x < iH]
                right_neck = [x for x in neck_cands if iH < x < iR]
                if not right_neck:
                    right_neck = [x for x in neck_cands if x > iH]
                if not left_neck or not right_neck:
                    continue
                iN1 = max(left_neck) if is_bottom else min(left_neck)
                iN2 = min(right_neck) if is_bottom else max(right_neck)
                if iN1 >= iN2:
                    continue
                nL = lows[iN1] if is_bottom else highs[iN1]
                nR = lows[iN2] if is_bottom else highs[iN2]

                # 要素3: 颈线斜率 (用相对斜率: 每根K线变动占颈线价的比例)
                line = G.line_from_points((iN1, nL), (iN2, nR))
                rel_slope = abs(line.slope) / max(abs(nL), 1e-9)
                if rel_slope > max_neckline_slope:
                    continue

                # 颈线价 (取靠近头部的位置)
                neck_val = line.at(iH)
                # 头相对颈线深度
                depth = ((neck_val - vH) / neck_val) if is_bottom else ((vH - neck_val) / neck_val)
                if depth < min_depth:
                    continue

                # 形态未被破坏:
                #   底部形态 —— 头部低于颈线是**形态本身的一部分**, 不能拿颈线做下限;
                #     真正的约束是: 头不能再深 (低于头 5% 以上视为形态失败, 可能是加速下跌)。
                #   顶部形态 —— 头部高于颈线同理; 约束是头不能更高。
                head_val = vH
                seg = lows[iL:iR + 1] if is_bottom else highs[iL:iR + 1]
                if is_bottom and min(seg) < head_val * 0.95:
                    continue
                if not is_bottom and max(seg) > head_val * 1.05:
                    continue

                # 时间对称性
                left_span = iH - iL
                right_span = iR - iH
                tsym = G.time_symmetry_ratio(left_span, right_span)
                lo_t, hi_t = time_sym_range
                if not (lo_t <= tsym <= hi_t):
                    continue

                # 质量分
                q_depth = score_similarity(depth, 0.35, min_depth)
                q_sym = score_similarity(sym, 1.0, 1.0 - symmetry_tol)
                q_slope = score_inverse(rel_slope, max_neckline_slope, 0.0)
                q_tsym = score_similarity(min(tsym, 1 / tsym if tsym > 0 else 0), 1.0, 0.5)
                quality = G.combine_quality(
                    (q_depth, 0.30), (q_sym, 0.25), (q_slope, 0.20), (q_tsym, 0.25))

                cand = PatternHit(
                    key=key, found=True, quality=quality,
                    points=[
                        {"idx": iL, "price": vL, "role": "左肩"},
                        {"idx": iN1, "price": nL, "role": "颈线点1"},
                        {"idx": iH, "price": vH, "role": "头"},
                        {"idx": iN2, "price": nR, "role": "颈线点2"},
                        {"idx": iR, "price": vR, "role": "右肩"},
                    ],
                    neckline=neck_val,
                    target=(neck_val + (neck_val - vH)) if is_bottom else (neck_val - (vH - neck_val)),
                    meta={
                        "depth": round(depth, 4),
                        "shoulder_symmetry": round(sym, 4),
                        "neckline_slope": round(rel_slope, 6),
                        "time_symmetry": round(tsym, 4),
                        "span": span,
                    },
                )
                if best is None or cand.quality > best.quality:
                    best = cand
            if best is not None and best.quality > 0.95:
                break
        if best is not None and best.quality > 0.95:
            break
    return best or hit

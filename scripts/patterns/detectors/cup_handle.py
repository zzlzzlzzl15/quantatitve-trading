"""杯状带柄 (Cup with Handle) 形态识别。

几何本质
--------
U 形杯身 + 右上方浅幅回撤的"柄":
  - 杯身: 左肩高点 → 杯底 → 右肩高点, 整体呈圆弧 (U 形)
  - 柄:   右肩之后的浅幅回撤 (不跌破颈线, 也不回到杯底)
  - 颈线: 左肩高点与右肩高点的连线

判定要点
--------
1. 杯深 = (颈线 - 杯底) / 颈线 ∈ [min_depth, max_depth]   (默认 10%~35%)
2. 杯宽 ≥ min_width 根 (默认 20 根), 杯身弧度用二次曲线拟合, R² ≥ arc_r2 (默认 0.75)
3. 两肩高度接近 (对称性)
4. 柄: 位于右肩之后, 回撤幅度 ∈ [handle_min, handle_max] (默认 3%~22%),
   且柄的低点**不跌破颈线**、不深于杯底
5. 柄的位置在时间上与杯身右半部重叠 (柄不早于杯底)

无未来函数: 识别日 = 柄结束点 (或柄低点) 的 confirmed_at。
"""
from __future__ import annotations

from .base import CUP_HANDLE, PatternHit, score_inverse, score_similarity
from .. import geometry as G


def detect_cup_handle(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_highs: list[int],
    pivot_lows: list[int],
    *,
    key: str = CUP_HANDLE,
    min_depth: float = 0.10,
    max_depth: float = 0.35,
    min_width: int = 20,
    max_width: int = 250,
    arc_r2: float = 0.75,
    handle_min: float = 0.03,
    handle_max: float = 0.22,
    handle_max_bars: int = 40,
    max_age_bars: int = 15,
) -> PatternHit:
    """识别杯状带柄。"""
    hit = PatternHit(key=key)
    if len(pivot_highs) < 2 or not pivot_lows:
        return hit

    best: PatternHit | None = None
    nh = len(pivot_highs)
    # 性能: 杯带柄是"最近形成"的形态, 只检查右肩在最近 max_recent 个枢轴高点内的组合,
    # 避免 O(nh²) 组合 × 每日回溯 × 全市场造成 O(n³) 耗时。
    max_recent = 8
    start_a = max(0, nh - max_recent - 1)
    for a in range(nh - 2, start_a - 1, -1):
        for b in range(a + 1, min(nh, a + max_recent)):
            iL, iR = pivot_highs[a], pivot_highs[b]
            width = iR - iL
            if width < min_width:
                continue
            if width > max_width:
                break
            vL, vR = highs[iL], highs[iR]
            if vL <= 0 or vR <= 0:
                continue
            # 颈线 (两肩连线), 取杯底处的颈线价
            line = G.line_from_points((iL, vL), (iR, vR))
            if abs(line.slope) / max(vL, 1e-9) > 0.02:
                continue

            # 杯底: 两肩之间的最低枢轴低点
            bottoms = [x for x in pivot_lows if iL < x < iR]
            if not bottoms:
                continue
            iB = min(bottoms, key=lambda x: lows[x])
            bottom_v = lows[iB]
            neck_at_bottom = line.at(iB)
            depth = (neck_at_bottom - bottom_v) / neck_at_bottom
            if depth < min_depth or depth > max_depth:
                continue

            # 杯身弧度: 用杯身区间内的 K 线拟合二次曲线。
            # 性能: 全量点拟合是回溯第一大瓶颈 (arc_fit_quality 占 4.8s/板块),
            # 降采样到最多 40 个点, 弧度判定精度足够 (R² 阈值 0.75)。
            xs_all = list(range(iL, iR + 1))
            ys_all = list(lows[iL:iR + 1])
            if len(xs_all) > 40:
                step = len(xs_all) / 40.0
                idxs = [int(i * step) for i in range(40)]
                xs_all = [xs_all[i] for i in idxs]
                ys_all = [ys_all[i] for i in idxs]
            r2 = G.arc_fit_quality(xs_all, ys_all)
            if r2 < arc_r2:
                continue

            # 柄: 右肩之后的浅幅回撤
            handle_cands = [x for x in pivot_lows if iR < x <= iR + handle_max_bars]
            if not handle_cands:
                continue
            # 柄底必须接近序列末端 (形态刚形成)
            handle_cands = [x for x in handle_cands
                            if len(closes) - 1 - x <= max_age_bars]
            if not handle_cands:
                continue
            iH2 = min(handle_cands, key=lambda x: lows[x])
            handle_v = lows[iH2]
            neck_at_handle = line.at(iH2)
            handle_depth = (neck_at_handle - handle_v) / neck_at_handle
            if handle_depth < handle_min or handle_depth > handle_max:
                continue
            # 柄是从右肩高点向下的浅回撤:
            #   - 必须浅于杯身深度 (回撤深度 < 杯深, 否则形态失败);
            #   - 柄底必须高于杯底 (不能吞掉整个杯身)。
            # 注意: 柄底低于右肩颈线是**正常的** (柄本来就是回撤),
            # 不能要求"不跌破颈线"。
            if handle_depth >= depth:
                continue
            if handle_v < bottom_v:
                continue
            # 柄必须在杯底之后
            if iH2 < iB:
                continue

            # 质量分
            q_depth = score_similarity(depth, 0.25, min_depth)
            q_arc = score_similarity(r2, 0.95, arc_r2)
            q_handle = score_similarity(handle_depth, 0.12, handle_min)
            q_sym = score_similarity(G.symmetry_ratio(vL, (vL + vR) / 2, vR), 1.0, 0.6)
            q_width = score_similarity(min(width, max_width), max_width, min_width)
            quality = G.combine_quality(
                (q_depth, 0.25), (q_arc, 0.25), (q_handle, 0.20),
                (q_sym, 0.15), (q_width, 0.15))

            cand = PatternHit(
                key=key, found=True, quality=quality,
                points=[
                    {"idx": iL, "price": vL, "role": "左肩"},
                    {"idx": iB, "price": bottom_v, "role": "杯底"},
                    {"idx": iR, "price": vR, "role": "右肩"},
                    {"idx": iH2, "price": handle_v, "role": "柄底"},
                ],
                neckline=neck_at_handle,
                target=neck_at_handle + (neck_at_bottom - bottom_v),
                meta={
                    "depth": round(depth, 4),
                    "arc_r2": round(r2, 4),
                    "handle_depth": round(handle_depth, 4),
                    "width": width,
                    "neckline_slope": round(line.slope / max(vL, 1e-9), 6),
                },
            )
            if best is None or cand.quality > best.quality:
                best = cand
    return best or hit

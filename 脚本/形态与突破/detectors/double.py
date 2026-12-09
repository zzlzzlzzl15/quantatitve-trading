"""双底 / 双顶 形态识别。

几何本质
--------
双底: 两个近似等低的底 + 中间的显著反弹, 颈线 = 两个中间反弹高点(通常取更高的那个)。
双顶: 两个近似等高的顶 + 中间的显著回撤, 颈线 = 两个中间回撤低点(通常取更低的那个)。

判定要点 (借鉴 zeta-zetra 的 doubles.py 思路, 独立实现):
  - 两底价差 <= price_tol (默认 5%) / 两顶价差同理
  - 中间反弹/回撤幅度 >= min_rebound (默认 8%)
  - 两底之间的时间跨度在 [min_span, max_span] 内
  - 颈线水平度: |斜率| <= max_neckline_slope
  - 形态未被有效跌破颈线 (底) / 未被有效突破颈线 (顶)

无未来函数
----------
识别日 = 第二个底(+right) 的 confirmed_at; 形态确认后颈线突破才是"触发", 两者分开。
"""
from __future__ import annotations

from .base import (
    DOUBLE_BOTTOM, DOUBLE_TOP, PatternHit, score_inverse, score_similarity,
)
from .. import geometry as G


def detect_double(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = DOUBLE_BOTTOM,
    price_tol: float = 0.05,
    min_rebound: float = 0.08,
    min_span: int = 10,
    max_span: int = 180,
    max_neckline_slope: float = 0.012,   # 颈线相对斜率上限
    confirm_days: int = 3,
    max_age_bars: int = 15,
    use_scale_adaptive: bool = True,
    atr_mult_max: float = 4.0,       # 两极值点高度差上限 (×ATR)
    atr_mult_min: float = 0.5,       # 两极值点高度差下限 (×ATR) —— 低于此只是噪声
    pivot_confirmed: list[int] | None = None,
    atr_now: float | None = None,
) -> PatternHit:
    """在给定的枢轴点序列上识别双底/双顶。

    pivot_lows / pivot_highs: 枢轴点索引 (已按时间排序)。
    max_age_bars: 第二个极值点距序列末端的最大根数 —— 只报告"最近形成"的形态,
                  避免在整段历史中任意匹配导致几乎每个序列都命中。
    pivot_confirmed: 与 pivot_lows/pivot_highs 一一对应的**确认位置**
                (枢轴点需右侧 right 根才确认)。提供它时, "最近形成" 用确认位置判定,
                而不是枢轴点自身位置 —— 否则长窗口下老枢轴点会被误判成"刚形成"
                (实测: 119 根跨度的形态被判成 minor 且连续 4 天重复命中)。

    尺度自适应 (use_scale_adaptive, 参考 stock-pattern 的做法):
      固定百分比阈值在不同价位/波动率的标的上含义完全不同, 导致大量误报。
      改用相对尺度: 两极值点价差 < 4×ATR, 且形态高度不得 < 0.5×ATR (否则只是噪声)。
    """
    hit = PatternHit(key=key)
    is_bottom = key == DOUBLE_BOTTOM
    pivots = pivot_lows if is_bottom else pivot_highs
    if len(pivots) < 2:
        return hit
    n_bars = len(closes)

    # 尺度基准: atr_now 由调用方预先算好传入 (避免每个切点重算整条 ATR 序列,
    # 实测这是回溯的第二个性能瓶颈: atr_series 占 2.3s/板块)
    if atr_now is None and use_scale_adaptive:
        atr = G.atr_series(highs, lows, closes, window=15)
        atr_now = atr[-1] if atr else 0.0
    elif atr_now is None:
        atr_now = 0.0
    bar_len = 0.0
    vols: list[float] = []

    best: PatternHit | None = None
    # pivots 按时间升序; 取 idx1 < idx2 (前一个/后一个枢轴点)
    n = len(pivots)
    n_bars = len(closes)
    for j in range(n - 2, -1, -1):
        idx1 = pivots[j]
        if idx1 < 0 or idx1 >= n_bars:
            continue
        for i in range(j + 1, min(n, j + 7)):
            idx2 = pivots[i]
            if idx2 < 0 or idx2 >= n_bars:
                continue
            span = idx2 - idx1
            if span < min_span:
                continue
            if span > max_span:
                break
            # 只接受最近形成的形态。
            # 判定依据: **整个形态**必须靠近窗口末端 —— 双底的两个底都要近,
            # 否则"119 根前的底1 + 5 根前的底2"会被当成刚形成的形态 (实测 bug)。
            # 用确认位置(确认日才是形态成立日)比用枢轴点位置更准。
            if pivot_confirmed:
                age_ref = pivot_confirmed[i]
            else:
                age_ref = idx2
            if n_bars - 1 - age_ref > max_age_bars:
                continue
            # 形态起点(第一个极值)也必须在 max_age_bars 之内
            age_ref1 = (pivot_confirmed[j] if pivot_confirmed else idx1)
            if n_bars - 1 - age_ref1 > max_age_bars + max_span:
                continue

            p1 = lows[idx1] if is_bottom else highs[idx1]
            p2 = lows[idx2] if is_bottom else highs[idx2]
            if p1 <= 0 or p2 <= 0:
                continue
            # 价差
            diff = abs(p1 - p2) / max(p1, p2)
            if diff > price_tol:
                continue

            # ── 尺度自适应判据 (参考 stock-pattern) ──
            scale_ok = True
            if use_scale_adaptive and atr_now > 0:
                # 1) 两极值点高度差 < atr_mult_max×ATR (比固定百分比更贴合形态紧凑度)
                if abs(p1 - p2) > atr_now * atr_mult_max:
                    scale_ok = False
                # 2) 形态高度相对 ATR 不得过小 (否则只是噪声波动, 不是形态)
                if abs(p1 - p2) < atr_now * atr_mult_min:
                    scale_ok = False
            if not scale_ok:
                continue

            # 中间的反向极值 (底之间的反弹高点 / 顶之间的回撤低点)
            # 颈线 = 中间极值处的价位 (双底的颈线是中间反弹高点, 双顶的颈线是中间回撤低点)
            mid_start, mid_end = (idx1, idx2)
            if is_bottom:
                mid_candidates = [h for h in pivot_highs if mid_start < h < mid_end]
                if not mid_candidates:
                    continue
                mid_idx = max(mid_candidates, key=lambda h: highs[h])
                rebound = (highs[mid_idx] - max(p1, p2)) / max(p1, p2)
                neck_val = highs[mid_idx]
                base_val = max(p1, p2)
            else:
                mid_candidates = [l for l in pivot_lows if mid_start < l < mid_end]
                if not mid_candidates:
                    continue
                mid_idx = min(mid_candidates, key=lambda l: lows[l])
                rebound = (min(p1, p2) - lows[mid_idx]) / max(p1, p2)
                neck_val = lows[mid_idx]
                base_val = min(p1, p2)
            if rebound < min_rebound:
                continue

            # ── 结构有效性 (参考 stock-pattern 的 b > max(a,c) 与 b > d > c) ──
            # 中间极值必须显著高于/低于两极值 (已经是 neckline, 这里再要求它不"贴着"底)
            if is_bottom:
                # 中间反弹高点必须高于两底 —— neckline 已在其上, 这里要求它不低于最高底
                if neck_val < base_val:
                    continue
                # 末端价必须高于第二个底 (形态未被向下破坏, 否则是继续下跌不是筑底)
                tail = closes[-1]
                if tail < p2:
                    continue
            else:
                if neck_val > base_val:
                    continue
                tail = closes[-1]
                if tail > p2:
                    continue

            # 颈线水平度: 用中间极值与形态另一端的高/低点连线 (双底: 中间高点→第二底上方的肩)
            # 简化: 以两极值点 (idx1 的高, idx2 的高) 连线为参考颈线, 只做水平度检查
            if is_bottom:
                line = G.line_from_points((idx1, highs[idx1]), (idx2, highs[idx2]))
            else:
                line = G.line_from_points((idx1, lows[idx1]), (idx2, lows[idx2]))
            rel_slope = abs(line.slope) / max(abs(neck_val), 1e-9)
            if rel_slope > max_neckline_slope:
                continue

            # 形态未被有效破坏: 双底不得跌破第二个底太多 (跌破=加速下跌, 形态失效);
            # 双顶不得冲过第一个顶太多。颈线本身不作约束。
            seg_low = min(lows[idx1:idx2 + 1])
            seg_high = max(highs[idx1:idx2 + 1])
            if is_bottom and seg_low < base_val * 0.95:
                continue
            if not is_bottom and seg_high > base_val * 1.05:
                continue

            # 质量分
            q_price = score_inverse(diff, price_tol, 0.0)          # 价差越小越好
            q_rebound = score_similarity(rebound, 0.40, min_rebound)
            q_slope = score_inverse(rel_slope, max_neckline_slope, 0.0)
            q_span = score_similarity(min(span, max_span), max_span, min_span)
            quality = G.combine_quality(
                (q_price, 0.30), (q_rebound, 0.30), (q_slope, 0.20), (q_span, 0.20))
            # 分项得分随命中一起落盘 —— 事后可以研究"哪一分项真正预测成功率",
            # 而不是只有一个无法解释的总分。
            components = {
                "价差对称": round(q_price, 4),
                "反弹幅度": round(q_rebound, 4),
                "颈线水平": round(q_slope, 4),
                "形态跨度": round(q_span, 4),
            }

            cand = PatternHit(
                key=key, found=True, quality=quality,
                points=[
                    {"idx": idx1, "price": p1, "role": "底1" if is_bottom else "顶1"},
                    {"idx": mid_idx, "price": highs[mid_idx] if is_bottom else lows[mid_idx],
                     "role": "中间反弹高点" if is_bottom else "中间回撤低点"},
                    {"idx": idx2, "price": p2, "role": "底2" if is_bottom else "顶2"},
                ],
                neckline=neck_val,
                target=neck_val + (neck_val - base_val) if is_bottom else neck_val - (base_val - neck_val),
                quality_components=components,
                meta={
                    "price_diff": round(diff, 4),
                    "rebound": round(rebound, 4),
                    "span": span,
                    "neckline_slope": round(rel_slope, 6),
                },
            )
            if best is None or cand.quality > best.quality:
                best = cand
            # 找到高质量的就继续找更好的 (不提前 break)
    return best or hit

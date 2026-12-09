"""V 形反转 —— 尖锐单底 + 强势反弹。

## 形态语义

V 形反转是最简洁的底部反转形态: 一段**陡峭的下跌**, 紧接着一段**陡峭的上涨**,
中间只有一个极低点。教科书定义强调三个特征:

1. **下跌斜率陡** —— 跌幅集中, 不是慢慢磨出来的
2. **反弹斜率陡** —— 反弹同样迅速, 不能是缓慢回升
3. **底部尖锐** —— 下跌与反弹的转折点明确, 没有平台整理

## 为什么单独识别

V 形与双底/头肩底是**不同的形态**:
- 双底: 两个低点 + 中间颈线, 形态持续时间长, 突破点在颈线
- V 形: 单个尖锐低点, 形态持续时间短, **突破点就是反弹高点本身**

形态越短, 突破越快 —— V 形的信号时效性远高于其它底部形态, 但噪声也更大,
所以对**斜率**和**反弹幅度**的要求必须严格。

## 方向对称

V 形反转的顶部镜像 (倒 V) 与底部用同一套代码: 把价格序列上下翻转,
底部 V 变成顶部倒 V。

## 无未来函数

只用传入窗口的 closes/highs/lows/volumes, 不向后引用。
颈线 = 反弹段的**末端极值**(底部 V = 反弹后的最高点) ——
突破它才确认 V 形成立。
"""
from __future__ import annotations

from quantlab.patterns import geometry as G
from quantlab.patterns.detectors.base import (
    DIRECTION,
    PatternHit,
    score_inverse,
    score_similarity,
)

V_REVERSAL = "v_reversal"
INVERTED_V_REVERSAL = "inverted_v_reversal"


def detect_v_reversal(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    volumes: list[float] | None = None,
    *,
    key: str = V_REVERSAL,
    window: int = 60,
    min_drop: float = 0.15,        # 最小跌幅 (相对下跌前高点)
    max_drop_bars: int = 25,       # 下跌段最长根数 (V 要快)
    min_drop_bars: int = 3,        # 下跌段最短根数
    min_rebound: float = 0.12,     # 反弹幅度 (相对低点)
    max_rebound_bars: int = 25,    # 反弹段最长根数
    min_slope_ratio: float = 1.0,  # 反弹斜率 / 下跌斜率 —— V 要求反弹不比下跌慢
    min_body_ratio: float = 0.5,   # 下跌段实体占比 (真正的急跌, 不是阴跌)
    atr_now: float | None = None,
) -> PatternHit:
    """识别 V 形反转 (底部) / 倒 V (顶部)。

    传 key=INVERTED_V_REVERSAL 时几何上下镜像。
    """
    hit = PatternHit(key=key)
    n = len(closes)
    # V 形是**短周期**形态 —— 下跌段 + 反弹段合计通常不超过 50 根。
    # 不要求整窗长于 window, 只要求够走完一次 V;
    # window 决定"最多往回看多少根去找低点与下跌起点"。
    min_bars = 10
    if n < min_bars:
        return hit

    is_bottom = DIRECTION.get(key, "bottom") == "bottom"
    # 翻转空间: 底部形态在正价空间, 顶部形态用**减法翻转** (x → -x)。
    # ⚠️ 不能用**乘法**翻转 (x → ±x) —— 价格恒为正, 乘 -1 后全为负,
    #    底部的"低点必须 > 0"守卫会把所有候选跳过, 倒 V 永远检不出。
    #    减法翻转把顶部映射到负价空间, 底部映射到正价空间, 语义一致。
    sign = 1.0 if is_bottom else -1.0
    pivot = 0.0 if is_bottom else (2.0 * max(closes) if closes else 0.0)

    # ── 在翻转空间里做统一的"底部"判定 ──
    c = [sign * (x - pivot) for x in closes]
    h = [sign * (x - pivot) for x in highs]
    low = [sign * (x - pivot) for x in lows]

    # 识别日 = 最后一根; 反弹必须已发生 (V 的"右半边")
    # 从最后一根往回找低点, 再往回找下跌起点
    best: PatternHit | None = None
    # ⚠️ 候选低点的搜索范围必须基于**实际窗口长度 n**, 不是 window 参数。
    #    window 只限制"最多往回看多少根", 而低点必须在**反弹段**里
    #    (末端往前 max_rebound_bars 根内), 否则 rebound_bars 会算成
    #    整个窗口长度, 恒超 max_rebound_bars → 全部候选被拒 (实测 0 命中)。
    span_limit = n

    # 候选低点: 末端往前 max_rebound_bars 根内 (V 的右半边必须在这之内)
    trough_hi = n - 3
    trough_lo = max(6, n - max_rebound_bars - 1)
    for trough in range(trough_hi, trough_lo, -1):
        v_trough = low[trough]
        if v_trough <= 0:
            continue

        # ── 右半边: 低点 → 末端 的反弹 ──
        rebound = (c[-1] - v_trough) / max(abs(v_trough), 1e-9)
        if rebound < min_rebound:
            continue
        rebound_bars = len(c) - 1 - trough
        if rebound_bars < 2 or rebound_bars > max_rebound_bars:
            continue

        # ── 左半边: 下跌起点 → 低点 ──
        # 下跌起点 = 低点之前价格**明显更高**的位置。
        # ⚠️ 不能简单地"从低点往前找第一个局部高点" —— 单调下跌段里每根 K 线
        #    都是局部高点, 会把起点错认成紧邻低点的那根, 导致跌幅几乎为 0。
        # 正确做法: 往前找**收盘价显著高于低点**的位置 (跌幅 > min_drop),
        #    取其中**最靠后**的那个作为下跌起点 —— 即下跌段的实际起点。
        search_lo = max(6, trough - max_drop_bars)
        if trough - search_lo < min_drop_bars:
            continue
        start = None
        for s in range(trough - 1, search_lo - 1, -1):
            drop_here = (c[s] - v_trough) / max(abs(c[s]), 1e-9)
            if drop_here >= min_drop:
                start = s
                break
        if start is None:
            continue

        peak = max(max(h[start:trough + 1]), c[start])
        drop = (peak - v_trough) / max(abs(peak), 1e-9)
        if drop < min_drop:
            continue
        drop_bars = trough - start + 1
        if drop_bars < min_drop_bars or drop_bars > max_drop_bars:
            continue

        # ── 斜率比较: 反弹不能比下跌慢 (V 的核心) ──
        drop_slope = drop / max(drop_bars, 1)
        rebound_slope = rebound / max(rebound_bars, 1)
        if rebound_slope < drop_slope * min_slope_ratio:
            continue

        # ── 下跌段的"急跌"特征: 实体占比 ──
        seg_c = c[start:trough + 1]
        seg_o = seg_c  # 没有 opens 时用收盘近似, 只做方向判断
        down_body = sum(1 for i in range(1, len(seg_c)) if seg_c[i] < seg_c[i - 1])
        body_ratio = down_body / max(len(seg_c) - 1, 1)
        if body_ratio < min_body_ratio:
            continue

        # ── 质量分 ──
        # 1) 跌幅够不够 (越大越像真 V, 但过大可能是崩盘)
        q_drop = score_similarity(min(drop, 0.60), 0.35, min_drop)
        # 2) 反弹幅度
        q_rebound = score_similarity(min(rebound, 0.60), 0.40, min_rebound)
        # 3) 斜率对称性 (反弹斜率 / 下跌斜率, 越接近 1 越对称)
        slope_ratio = rebound_slope / max(drop_slope, 1e-12)
        q_slope = score_similarity(min(slope_ratio, 2.0), 1.6, min_slope_ratio)
        # 4) 下跌速度 (越快越尖锐)
        q_speed = score_inverse(drop_bars / max(max_drop_bars, 1), 0.0, 1.0)
        # 5) 急跌特征 (实体占比)
        q_body = score_similarity(body_ratio, 0.8, min_body_ratio)
        quality = G.combine_quality(
            (q_drop, 0.24), (q_rebound, 0.24), (q_slope, 0.24),
            (q_speed, 0.14), (q_body, 0.14),
        )
        components = {
            "跌幅": round(q_drop, 4),
            "反弹幅度": round(q_rebound, 4),
            "斜率对称": round(q_slope, 4),
            "下跌速度": round(q_speed, 4),
            "急跌特征": round(q_body, 4),
        }

        # ── 颈线 = 反弹段的末端极值 (突破它才确认 V 成立) ──
        # ⚠️ 必须在**翻转空间**里算, 再转回原价格。
        #    倒 V 时翻转空间的 h 是原序列的 low, 若直接用原始 l 取 min,
        #    会取到"反弹段的最高点" —— 方向完全反了 (曾导致倒 V 检不出)。
        neck_signed = max(h[trough:])          # 翻转空间: 反弹段的最高点
        neck_val = pivot + sign * neck_signed  # 转回原价格
        target = neck_val
        height = abs(neck_val - closes[trough])
        height_pct = height / max(abs(neck_val), 1e-9)

        cand = PatternHit(
            key=key, found=True, quality=quality,
            points=[
                # ⚠️ 角色名必须按方向区分, 不能沿用底部 V 的命名:
                #   底部 V: 下跌起点 → V 型底 → 反弹末端
                #   顶部倒 V: 上涨起点 → 倒 V 顶 → 下跌末端
                # 旧实现两个方向都用 "下跌起点/反弹末端", 导致倒 V 的语义反了
                # (实测倒 V 只有 451 个事件 vs V 形 4130 个, 差 9 倍)。
                {"idx": start, "price": closes[start],
                 "role": "下跌起点" if is_bottom else "上涨起点"},
                {"idx": trough, "price": closes[trough],
                 "role": "V 型底" if is_bottom else "倒 V 顶"},
                {"idx": len(c) - 1, "price": closes[-1],
                 "role": "反弹末端" if is_bottom else "下跌末端"},
            ],
            neckline=neck_val,
            target=target,
            scale="minor",
            height=height,
            height_pct=height_pct,
            quality_components=components,
            meta={
                "drop": round(drop, 4),
                "rebound": round(rebound, 4),
                "drop_bars": drop_bars,
                "rebound_bars": rebound_bars,
                "slope_ratio": round(slope_ratio, 4),
                "body_ratio": round(body_ratio, 4),
                "trough_idx": trough,
            },
        )
        if best is None or cand.quality > best.quality:
            best = cand

    return best or hit


DETECTORS = {
    V_REVERSAL: detect_v_reversal,
}

"""潜伏底 (Latent Bottom) 与圆弧底/圆弧顶 形态识别 —— 纯统计形态, 不依赖枢轴点。

潜伏底 (对应"庄家收集筹码"的量化)
--------------------------------
《日本蜡烛图新技术》中的潜伏底: 价格在**极窄幅**的区间内横盘很久, 形似潜伏,
末端突然放量启动。判据 (全部基于统计, 无需枢轴点):

1. **前期下跌**: 窗口起点前的跌幅 ≥ min_drop (默认 20%)
2. **窄幅整理**: 整理期价格区间宽度 (max-min)/min ≤ max_range (默认 12%)
3. **波动收缩**: 整理期日波动率中位数 ≤ 前期波动率的 shrink_vol 倍 (默认 60%)
4. **量能萎缩**: 整理期均量 ≤ 前期均量的 shrink_vol_mult 倍 (默认 70%)
5. **末端启动**: 最后 launch_days 根内放量上涨 (量比 ≥ vol_surge 且收阳)

圆弧底 / 圆弧顶 (Rounding Bottom / Top)
--------------------------------------
长期圆弧形反转, 无明确枢轴点:
1. 前期下跌 (底) / 上涨 (顶) ≥ min_drop
2. 形态期内价格变动**逐渐收窄** (圆弧拟合 R² ≥ r2_threshold)
3. 成交量同步萎缩后温和放大 (量价配合)

无未来函数: 全部特征只使用截至识别日的数据; 整理期窗口的末端即为识别日。
"""
from __future__ import annotations

import math

from .base import LATENT_BOTTOM, ROUNDING_BOTTOM, ROUNDING_TOP, PatternHit, score_similarity
from .. import geometry as G


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def detect_latent_bottom(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    volumes: list[float],
    *,
    key: str = LATENT_BOTTOM,
    lookback: int = 60,
    min_drop: float = 0.20,
    max_range: float = 0.12,
    shrink_vol: float = 0.60,
    shrink_vol_mult: float = 0.70,
    vol_surge: float = 1.5,
    launch_days: int = 3,
) -> PatternHit:
    """识别潜伏底 (底部) / 圆弧底 (同族, 用更宽松的参数)。"""
    hit = PatternHit(key=key)
    n = len(closes)
    if n < lookback + 10:
        return hit

    # 识别日 = 最后一根; 整理期 = [n-lookback, n-launch_days]
    cons_end = n - launch_days
    cons_start = cons_end - lookback
    if cons_start < 10:
        return hit

    pre_start = max(0, cons_start - lookback)
    pre = closes[pre_start:cons_start]
    cons = closes[cons_start:cons_end]
    if len(pre) < 10 or len(cons) < 10:
        return hit

    # 1) 前期下跌
    drop = (max(pre) - min(cons)) / max(pre) if max(pre) > 0 else 0.0
    if drop < min_drop:
        return hit

    # 2) 窄幅整理
    lo_p, hi_p = min(cons), max(cons)
    if lo_p <= 0:
        return hit
    rng = (hi_p - lo_p) / lo_p
    if rng > max_range:
        return hit

    # 3) 波动收缩 (日收益绝对值中位数)
    def _vol(seg: list[float]) -> float:
        # 用均值而非中位数: 持续下跌段每根都有波动, 均值能稳定反映;
        # 中位数在"半段水平"时会被压到 0 造成除零。
        rets = [abs(seg[i] / seg[i - 1] - 1) for i in range(1, len(seg)) if seg[i - 1] > 0]
        return sum(rets) / len(rets) if rets else 0.0

    v_pre, v_cons = _vol(pre), _vol(cons)
    if v_pre <= 0 or v_cons > v_pre * shrink_vol:
        return hit

    # 4) 量能萎缩
    vol_pre = _median(volumes[pre_start:cons_start]) if volumes else 0.0
    vol_cons = _median(volumes[cons_start:cons_end]) if volumes else 0.0
    if vol_pre <= 0 or vol_cons > vol_pre * shrink_vol_mult:
        return hit

    # 5) 末端启动
    launch = closes[cons_end:n]
    launch_vols = volumes[cons_end:n] if volumes else []
    if len(launch) == 0:
        return hit
    up = launch[-1] > launch[0]
    vol_ok = True
    if launch_vols and vol_cons > 0:
        vol_ok = max(launch_vols) >= vol_cons * vol_surge
    if not (up and vol_ok):
        return hit

    # 质量分
    q_range = score_similarity(max_range - rng, max_range, 0.0)
    q_shrink = score_similarity(1.0 - v_cons / v_pre, 0.5, 0.0)
    q_vol = score_similarity(1.0 - vol_cons / vol_pre, 0.5, 0.0)
    q_drop = score_similarity(drop, 0.60, min_drop)
    quality = G.combine_quality(
        (q_range, 0.30), (q_shrink, 0.25), (q_vol, 0.25), (q_drop, 0.20))

    return PatternHit(
        key=key, found=True, quality=quality,
        points=[
            {"idx": cons_start, "price": cons[0], "role": "整理起点"},
            {"idx": cons_end - 1, "price": cons[-1], "role": "整理终点"},
            {"idx": n - 1, "price": closes[-1], "role": "启动"},
        ],
        neckline=hi_p,
        target=hi_p + (hi_p - lo_p),
        meta={
            "drop": round(drop, 4),
            "range": round(rng, 4),
            "vol_shrink": round(v_cons / v_pre, 4) if v_pre > 0 else None,
            "volume_shrink": round(vol_cons / vol_pre, 4) if vol_pre > 0 else None,
            "cons_days": lookback,
        },
    )


def detect_rounding(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    volumes: list[float],
    *,
    key: str = ROUNDING_BOTTOM,
    lookback: int = 120,
    min_drop: float = 0.20,
    r2_threshold: float = 0.80,
    vol_shrink: float = 0.75,
    check_volume: bool = True,
) -> PatternHit:
    """识别圆弧底 / 圆弧顶 (长周期圆弧形反转)。

    check_volume: 是否启用量能萎缩判据。
        - 板块/个股: True (底部的量能萎缩是特征之一);
        - **指数: False** —— 指数成交量是成分股成交量汇总, 底部放量期反而放大,
          该判据在指数上系统性失效 (实测: 287 个几何上合格的片段被量能判据全部挡掉)。
    """
    hit = PatternHit(key=key)
    n = len(closes)
    if n < lookback + 10:
        return hit
    is_bottom = key == ROUNDING_BOTTOM

    seg = closes[n - lookback:n]
    pre = closes[max(0, n - 2 * lookback):n - lookback]
    if len(pre) < 10:
        return hit

    if is_bottom:
        drop = (max(pre) - min(seg)) / max(pre) if max(pre) > 0 else 0.0
        if drop < min_drop:
            return hit
        # 圆弧: 前期跌幅大, 后期跌幅收窄 → 用分段跌幅的单调性检查
        half = len(seg) // 2
        d1 = (max(seg[:half]) - min(seg[:half])) / max(max(seg[:half]), 1e-9)
        d2 = (max(seg[half:]) - min(seg[half:])) / max(max(seg[half:]), 1e-9)
        if d2 >= d1:
            return hit
    else:
        rise = (max(seg) - min(pre)) / max(min(pre), 1e-9)
        if rise < min_drop:
            return hit
        half = len(seg) // 2
        r1 = (max(seg[:half]) - min(seg[:half])) / max(max(seg[:half]), 1e-9)
        r2 = (max(seg[half:]) - min(seg[half:])) / max(max(seg[half:]), 1e-9)
        if r2 >= r1:
            return hit

    # 二次曲线拟合优度
    xs = list(range(len(seg)))
    r2_fit = G.arc_fit_quality(xs, seg)
    if r2_fit < r2_threshold:
        return hit

    # 量能: 前期放量 → 后期萎缩 (底部) / 前期缩量 → 后期放量 (顶部)
    if volumes and check_volume:
        v_pre = _median(volumes[max(0, n - 2 * lookback):n - lookback])
        v_seg = _median(volumes[n - lookback:])
        if v_pre > 0 and v_seg > v_pre * vol_shrink:
            return hit

    q_fit = score_similarity(r2_fit, 0.98, r2_threshold)
    q_drop = score_similarity(drop if is_bottom else
                              (max(seg) - min(pre)) / max(min(pre), 1e-9), 0.6, min_drop)
    quality = G.combine_quality((q_fit, 0.6), (q_drop, 0.4))

    return PatternHit(
        key=key, found=True, quality=quality,
        points=[
            {"idx": n - lookback, "price": seg[0], "role": "形态起点"},
            {"idx": n - 1, "price": closes[-1], "role": "形态终点"},
        ],
        neckline=max(seg) if is_bottom else min(seg),
        meta={"r2": round(r2_fit, 4), "lookback": lookback},
    )

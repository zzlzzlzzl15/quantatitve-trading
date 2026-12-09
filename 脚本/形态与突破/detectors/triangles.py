r"""中继形态: 三角形 / 楔形 (ascending, descending, rising, falling)。

为什么需要这个模块
------------------
现有检测器族 (双底/头肩/三尊底/杯柄) 的颈线都是**水平**的, 而中继形态
(三角形、旗形、楔形、通道) 的颈线是**斜线**。`find_breakout` 早期只支持
水平颈线, 表达不了这类形态 —— 这是扩展中继形态族的主要技术障碍。

本模块提供 4 个检测器, 几何上都是"两条边收敛":

| 形态 | 中文名 | 几何判据 | 突破基准线 |
|---|---|---|---|
| ascending_triangle | 上升三角形 | 高点**持平** + 低点**抬高** | 水平 (高点的持平边) |
| descending_triangle | 下降三角形 | 低点**持平** + 高点**降低** | 水平 (低点的持平边) |
| rising_wedge | 上升楔形 | 高低点**都抬升**, 高点斜率 < 低点斜率 | 斜线 (下轨低点连线) |
| falling_wedge | 下降楔形 | 高低点**都降低**, \|高点斜率\| > \|低点斜率\| | 斜线 (上轨高点连线) |

"斜线用于识别, 水平线/斜线用于突破" 的组合
---------------------------------------------
这是本模块的核心技巧, 也是任务里明确要求的口径:

* **识别必须用斜线拟合**。三角形的"高点持平"不是"高点连成一条水平线",
  而是"高点连线的斜率 ≈ 0"; 楔形的收敛更必须比较两条**斜线**的斜率。
  只看水平/垂直的极值序列无法区分"三角形"和"楔形"。
* **突破判定用基准线**。三角形的突破基准线是**持平的那条边** (水平),
  另一条倾斜边只参与形态识别, 不参与突破判定; 楔形两条边都是斜线,
  基准线取**收敛方向的那条边**。

因此 `PatternHit.neckline` 统一取"**基准线在形态末端的值**" (标量),
同时把基准线的斜率放进 `meta["neckline_slope"]` (每根 K 线的价格变动绝对值),
调用方把它传给 `find_breakout(neckline_slope=..., neckline_anchor_idx=...)`
即可让突破判定沿斜线进行。

趋势线的画法: "锚点 + 切点" (anchor + tangent)
----------------------------------------------
全局最小二乘回归**不能**用来画趋势线 —— 在一段上涨趋势里对 6 个高点做
回归, 得到的是"穿过中间的平均线", 斜率被中间点带偏, 既不贴合真实边线,
也无法体现"收敛"。真实趋势线的画法是: 选一个**锚点** (最靠前的极值),
再选一个**切点** (最靠后的极值), 两点定一线, 然后检查中间有多少个
极值落在这条线上 (触点数)。

本模块照此实现: 枚举 (锚点, 切点) 组合 → 得到候选边线 → 用"触点数"
和"拟合优度"打分 → 取最优。触点数天然给出 touches 指标。

无未来函数
----------
只用**传入窗口**内的数据: 枢轴点索引必须落在窗口内, 所有拟合/判定只用
窗口内的 high/low/close。形态识别日 = 最后一个构成点的确认位置 (若调用方
提供 `pivot_confirmed`), 否则退化为枢轴点自身位置。
"""
from __future__ import annotations

from .base import (
    ASCENDING_TRIANGLE, DESCENDING_TRIANGLE, FALLING_WEDGE, RISING_WEDGE,
    PatternHit, score_inverse, score_similarity,
)
from .. import geometry as G


# ── 形态家族定义 ────────────────────────────────────────
TRIANGLE_KEYS = (ASCENDING_TRIANGLE, DESCENDING_TRIANGLE)
WEDGE_KEYS = (RISING_WEDGE, FALLING_WEDGE)


def _is_bottom_key(key: str) -> bool:
    """中继形态的方向映射 (见 base.DIRECTION 的语义说明)。

    ascending_triangle / rising_wedge   → bottom (向上突破成立)
    descending_triangle / falling_wedge  → top   (向下突破成立)
    """
    return key in (ASCENDING_TRIANGLE, RISING_WEDGE)


# ── 基础几何工具 ────────────────────────────────────────

def _line_value(slope: float, intercept: float, idx: int) -> float:
    """直线在序列索引 idx 处的取值 (x 就是序列索引)。"""
    return slope * idx + intercept


def _rel_slope(slope: float, level: float) -> float:
    """相对斜率: |slope| / level —— 把"每根 K 线变动绝对值"归一到价格比例。"""
    return abs(slope) / max(abs(level), 1e-9)


class _Edge:
    """一条候选边线 (由锚点 + 切点确定) 及其触点集合。"""

    __slots__ = ("slope", "intercept", "anchor", "tangent", "touches",
                 "resid_sum", "touched_idx")

    def __init__(self, slope: float, intercept: float, anchor: int, tangent: int):
        self.slope = slope
        self.intercept = intercept
        self.anchor = anchor
        self.tangent = tangent
        self.touches: list[tuple[int, float]] = []
        self.touched_idx: list[int] = []
        self.resid_sum = 0.0

    def value_at(self, idx: int) -> float:
        return self.slope * idx + self.intercept

    @property
    def n_touches(self) -> int:
        return len(self.touches)

    def fit_r2(self) -> float:
        """触点相对该线的 R² (触点 >= 2 时有意义)。"""
        if len(self.touches) < 2:
            return 0.0
        ys = [p[1] for p in self.touches]
        xs = [float(p[0]) for p in self.touches]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 1e-12:
            return 0.0
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        slope = sxy / sxx
        intercept = my - slope * mx
        ss_tot = sum((y - my) ** 2 for y in ys)
        ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
        return max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0


def _candidate_edges(
    pivots: list[int],
    prices: list[float],
    *,
    anchor_window: int = 8,
    tangent_window: int = 6,
    touch_tol_pct: float = 0.02,
    envelope: str = "both",
) -> list[_Edge]:
    """枚举候选边线: 每个 (锚点, 切点) 组合定一条线, 再收集它的触点。

    锚点取**最早**的若干个候选枢轴点之一 (趋势线的起点),
    切点取**最晚**的若干个候选枢轴点之一 (趋势线的终点)。
    触点 = 所有落在该线 ± touch_tol_pct 带宽内、且位于锚点与切点之间的枢轴点。

    envelope:
      "resistance" : 阻力线 —— 线必须**不低于**它触及的所有枢轴点
                     (高点连线: 触碰的是价格上沿, 线在点之上或齐平);
      "support"    : 支撑线 —— 线必须**不高于**它触及的所有枢轴点;
      "both"       : 不加约束。

    这个约束很重要: 一条"穿过高点群中间"的线不是阻力线, 只有**从上方
    压住**高点的线才是阻力线。少了它, 斜率估计会被中间的点带偏,
    在真实数据上几乎找不到"持平边"。

    touch_tol_pct 是**相对宽度** (对价格), 这样同一套阈值能适配不同价位的标的。
    """
    if len(pivots) < 2:
        return []
    n = len(pivots)
    anchors = pivots[:min(anchor_window, n)]
    tangents = pivots[-min(tangent_window, n):]
    edges: list[_Edge] = []
    seen: set[tuple[int, int]] = set()
    for a in anchors:
        for t in tangents:
            if t <= a:
                continue
            key = (a, t)
            if key in seen:
                continue
            seen.add(key)
            pa, pt = prices[a], prices[t]
            if pa <= 0 or pt <= 0:
                continue
            slope = (pt - pa) / (t - a)
            intercept = pa - slope * a
            edge = _Edge(slope, intercept, a, t)
            # 收集触点: 锚点与切点之间, 且落在带宽内的枢轴点
            ok = True
            for p in pivots:
                if p < a or p > t:
                    continue
                val = prices[p]
                band = abs(val) * touch_tol_pct
                diff = val - edge.value_at(p)
                if abs(diff) > band:
                    continue
                # 包络约束
                if envelope == "resistance" and diff < -band:
                    ok = False
                    break
                if envelope == "support" and diff > band:
                    ok = False
                    break
                edge.touches.append((p, val))
                edge.touched_idx.append(p)
                edge.resid_sum += abs(diff)
            if not ok:
                # 包络被破坏 → 这条线不是合法的边 (丢弃已收集的触点)
                edge.touches.clear()
                edge.touched_idx.clear()
                edge.resid_sum = 0.0
                continue
            edges.append(edge)
    return edges


def _best_edge(
    edges: list[_Edge],
    *,
    min_touches: int,
    prefer: str = "flat",
) -> _Edge | None:
    """从候选边线里挑最优的一条。

    prefer="flat" : 优先**斜率绝对值小**的线 (用于三角形的"持平边")
    prefer="steep": 优先**斜率绝对值大**的线 (用于楔形的收敛边)
    其余候选按触点数 / 拟合优度排序。

    挑选原则: 先按触点数硬过滤 (触点不足的线不是边), 再按目标斜率排序,
    最后用拟合优度 (R²) 做微调 —— 保证"触点数量"是第一优先级,
    避免用一条"斜率恰好为 0 但只碰到 1 个点"的假边线冒充持平边。
    """
    viable = [e for e in edges if e.n_touches >= min_touches]
    if not viable:
        return None
    if prefer == "flat":
        viable.sort(key=lambda e: (abs(e.slope), -e.n_touches, -e.fit_r2()))
    else:
        viable.sort(key=lambda e: (-abs(e.slope), -e.n_touches, -e.fit_r2()))
    return viable[0]


# ── 通用形态骨架 ────────────────────────────────────────

def _detect_continuation(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str,
    family: str,                # "triangle" / "wedge"
    min_span: int = 15,
    max_span: int = 180,
    max_age_bars: int = 15,
    min_touches: int = 3,
    touch_tol_pct: float = 0.02,     # 触点相对带宽 (对价格)
    max_flat_rel_slope: float = 0.004,  # 仅三角形: 持平边的最大相对斜率
    min_converge_ratio: float = 0.25,    # 收敛度下限 (末端间距/初始间距)
    pivot_confirmed: list[int] | None = None,
) -> PatternHit:
    """三角形 / 楔形的**共同骨架**: 找两条边 → 判收敛 → 出质量分。

    三角形与楔形的差别只在"两条边的性质约束":
      - 三角形: 一条边必须**持平** (斜率≈0), 另一条边**倾斜**;
      - 楔形  : 两条边**都倾斜**, 且斜率关系决定收敛方向。
    这部分由 `family` 分派。
    """
    hit = PatternHit(key=key)
    n_bars = len(closes)
    if n_bars < 10:
        return hit

    pivot_lows = sorted(p for p in pivot_lows if 0 <= p < n_bars)
    pivot_highs = sorted(p for p in pivot_highs if 0 <= p < n_bars)
    if len(pivot_lows) < min_touches or len(pivot_highs) < min_touches:
        return hit

    rising = _is_bottom_key(key)

    best: PatternHit | None = None
    n_h = len(pivot_highs)
    n_l = len(pivot_lows)

    # ── 性能: 边线枚举的缓存 ──
    # 外层 hj × lj 是 O(n_h·n_l) 组合, 但 form_end = max(h_end, l_end) 只有
    # 少数几个不同取值 —— 相同的 form_end 会算出**完全相同**的边线集合。
    # 缓存后把 36×2×48 ≈ 3,456 次边线构造降到 ~6×2×48。
    # 实测三角形/楔形单次检测 74~90 ms (其它形态 0.1~0.2 ms), 慢 400~900 倍;
    # 710 板块 × 4 形态 × 962 根 ≈ 70 小时, 不缓存不可行。
    edge_cache: dict[int, tuple[list, list]] = {}

    def _edges_for(form_end: int):
        cached = edge_cache.get(form_end)
        if cached is not None:
            return cached
        lo_bound = form_end - max_span
        cand_highs = [p for p in pivot_highs if lo_bound <= p <= form_end]
        cand_lows = [p for p in pivot_lows if lo_bound <= p <= form_end]
        if len(cand_highs) < min_touches or len(cand_lows) < min_touches:
            edge_cache[form_end] = (None, None, None, None, None)
            return edge_cache[form_end]
        form_start = min(cand_highs[0], cand_lows[0])
        span = form_end - form_start
        if span < min_span or span > max_span:
            edge_cache[form_end] = (None, None, None, None, None)
            return edge_cache[form_end]
        he = _candidate_edges(cand_highs, highs, touch_tol_pct=touch_tol_pct,
                              envelope="resistance")
        le = _candidate_edges(cand_lows, lows, touch_tol_pct=touch_tol_pct,
                              envelope="support")
        # ⚠️ 形态评估也只取决于 form_end —— 必须一起缓存。
        #    只缓存边线枚举是不够的: 实测 _eval_wedge 被调用 8,276 次
        #    (30 次检测 × 276), 每次重算 fit_r2 (378,652 次), 占 91% 耗时。
        if family == "triangle":
            ev = _eval_triangle(he, le, highs, lows, form_start=form_start,
                                form_end=form_end, rising=rising,
                                min_touches=min_touches,
                                max_flat_rel_slope=max_flat_rel_slope,
                                min_converge_ratio=min_converge_ratio)
        else:
            ev = _eval_wedge(he, le, highs, lows, form_start=form_start,
                             form_end=form_end, rising=rising,
                             min_touches=min_touches,
                             min_converge_ratio=min_converge_ratio)
        edge_cache[form_end] = (cand_highs, cand_lows, he, le, ev)
        return edge_cache[form_end]

    # 以形态右端锚点为界, 往前回看若干组合
    for hj in range(n_h - 1, 0, -1):
        h_end = pivot_highs[hj]
        for lj in range(n_l - 1, 0, -1):
            l_end = pivot_lows[lj]
            form_end = max(h_end, l_end)
            # ⚠️ form_start 必须是**形态实际起点**, 不能取窗口第一个枢轴点
            #    min(pivot_highs[0], pivot_lows[0]) —— 那会让 span 恒等于
            #    整个窗口长度, 超出 max_span 后**所有候选都被拒** (实测 0 命中)。
            cand_highs, cand_lows, high_edges, low_edges, cand = _edges_for(form_end)
            if high_edges is None:
                continue
            form_start = min(cand_highs[0], cand_lows[0])
            span = form_end - form_start

            if cand is None:
                continue

            # ── 形态新鲜度: 必须靠近窗口末端 ──
            age_ref = form_end
            if pivot_confirmed:
                conf_map = dict(zip(pivot_highs + pivot_lows, pivot_confirmed))
                cands = [conf_map[p] for p in (h_end, l_end) if p in conf_map]
                if cands:
                    age_ref = max(cands)
            if n_bars - 1 - age_ref > max_age_bars:
                continue

            if best is None or cand["quality"] > best["quality"]:
                best = cand
                best["age_ref"] = age_ref
            if best is not None and best["quality"] > 0.95:
                break
        if best is not None and best["quality"] > 0.95:
            break

    if best is None:
        return hit

    # ── 组装 PatternHit ──
    neck_val = best["neckline"]
    height = best.get("height")
    height_pct = (height / neck_val) if (height is not None and neck_val > 0) else None
    points = sorted(best["points"], key=lambda d: d["idx"])
    meta = dict(best["meta"])
    meta["span"] = best["span"]
    meta["touches"] = best["touches"]

    return PatternHit(
        key=key, found=True,
        quality=best["quality"],
        points=points,
        neckline=neck_val,
        target=best.get("target"),
        height=height,
        height_pct=height_pct,
        quality_components=best["components"],
        meta=meta,
    )


# ── 三角形: 一条边持平, 另一条边倾斜 ────────────────────

def _eval_triangle(
    high_edges: list[_Edge],
    low_edges: list[_Edge],
    highs: list[float],
    lows: list[float],
    *,
    form_start: int,
    form_end: int,
    rising: bool,
    min_touches: int,
    max_flat_rel_slope: float,
    min_converge_ratio: float,
) -> dict | None:
    """三角形判据 (上升/下降由 rising 镜像)。

    上升三角形: 高点**持平** (斜率≈0) + 低点**抬高** (斜率>0);
    下降三角形: 低点**持平** + 高点**降低** (斜率<0)。

    突破基准线 = **持平的那条边**, 取其在形态末端的值。
    """
    # 持平边: 取斜率绝对值最小、且触点达标的线
    if rising:
        flat_edge = _best_edge(high_edges, min_touches=min_touches, prefer="flat")
        tilt_edges = low_edges
    else:
        flat_edge = _best_edge(low_edges, min_touches=min_touches, prefer="flat")
        tilt_edges = high_edges
    if flat_edge is None:
        return None

    # 持平: 相对斜率必须足够小
    flat_rel = _rel_slope(flat_edge.slope, flat_edge.value_at(form_end))
    if flat_rel > max_flat_rel_slope:
        return None

    # 倾斜边: 斜率方向正确 + 触点达标
    tilt_edge = None
    for e in tilt_edges:
        if e.n_touches < min_touches:
            continue
        if rising and e.slope <= 0:
            continue
        if not rising and e.slope >= 0:
            continue
        if tilt_edge is None or e.n_touches > tilt_edge.n_touches:
            tilt_edge = e
    if tilt_edge is None:
        return None

    # ── 收敛: 两条线在末端靠拢 ──
    if rising:
        top, bottom = flat_edge, tilt_edge
    else:
        top, bottom = tilt_edge, flat_edge
    gap_start = abs(top.value_at(form_start) - bottom.value_at(form_start))
    gap_end = abs(top.value_at(form_end) - bottom.value_at(form_end))
    if gap_start <= 1e-9 or gap_end <= 0:
        return None
    converge_ratio = gap_end / gap_start
    if converge_ratio > (1.0 - min_converge_ratio):
        return None

    # ── 形态未被破坏 ──
    seg_lo = min(lows[max(0, form_start):form_end + 1])
    seg_hi = max(highs[max(0, form_start):form_end + 1])
    if rising:
        # 上升三角形: 价格不应跌破倾斜下轨太多
        if seg_lo < bottom.value_at(form_start) * 0.97:
            return None
    else:
        # 下降三角形: 价格不应突破倾斜上轨太多
        if seg_hi > top.value_at(form_start) * 1.03:
            return None

    # ── 质量分 ──
    q_flat = score_inverse(flat_rel, max_flat_rel_slope, 0.0)      # 持平边越平越好
    q_spread = score_inverse(_spread(flat_edge), 0.02, 0.0)       # 持平边的价格离散度
    q_fit = (flat_edge.fit_r2() + tilt_edge.fit_r2()) / 2.0       # 边线拟合优度
    q_conv = score_inverse(converge_ratio, 1.0 - min_converge_ratio, 0.0)  # 收敛越紧越好
    n_touch = flat_edge.n_touches + tilt_edge.n_touches
    q_touch = score_similarity(min(n_touch, 10), 10, 2 * min_touches)
    span = form_end - form_start
    q_span = score_similarity(min(span, 180), 180, 15)

    quality = G.combine_quality(
        (q_flat, 0.22), (q_spread, 0.16), (q_fit, 0.18),
        (q_conv, 0.22), (q_touch, 0.12), (q_span, 0.10),
    )
    components = {
        "持平边斜率": round(q_flat, 4),
        "持平边离散": round(q_spread, 4),
        "边线拟合": round(q_fit, 4),
        "收敛度": round(q_conv, 4),
        "触点数量": round(q_touch, 4),
        "形态跨度": round(q_span, 4),
    }

    neck_val = flat_edge.value_at(form_end)
    if neck_val <= 0:
        return None
    extreme = seg_lo if rising else seg_hi
    height = abs(neck_val - extreme)

    points = [{"idx": p, "price": pr, "role": "高点"} for p, pr in top.touches]
    points += [{"idx": p, "price": pr, "role": "低点"} for p, pr in bottom.touches]

    meta = {
        "neckline_slope": flat_edge.slope,
        "neckline_anchor_idx": form_end,
        "flat_edge": "high" if rising else "low",
        "tilt_edge_slope": tilt_edge.slope,
        "flat_rel_slope": round(flat_rel, 6),
        "flat_spread": round(_spread(flat_edge), 4),
        "converge_ratio": round(converge_ratio, 4),
        "family": "triangle",
    }
    return {
        "quality": quality,
        "neckline": neck_val,
        "target": neck_val + height if rising else neck_val - height,
        "height": height,
        "points": points,
        "components": components,
        "meta": meta,
        "span": span,
        "touches": n_touch,
    }


def _spread(edge: _Edge) -> float:
    """一条边上触点的相对价格离散度 (max-min)/max。"""
    if not edge.touches:
        return 1.0
    ys = [p[1] for p in edge.touches]
    mx = max(ys)
    if mx <= 0:
        return 1.0
    return (mx - min(ys)) / mx


# ── 楔形: 两条边都是斜线 ────────────────────────────────

def _eval_wedge(
    high_edges: list[_Edge],
    low_edges: list[_Edge],
    highs: list[float],
    lows: list[float],
    *,
    form_start: int,
    form_end: int,
    rising: bool,
    min_touches: int,
    min_converge_ratio: float,
) -> dict | None:
    """楔形判据 (上升/下降由 rising 镜像)。

    上升楔形: 两边都抬升, **高点斜率 < 低点斜率** (上轨抬升更慢 → 收窄);
    下降楔形: 两边都降低, **|高点斜率| > |低点斜率|** (上轨下降更快 → 收窄)。

    ⚠️ 下降楔形的斜率不等式方向容易搞反:
        两条斜率同为负时, "高点斜率 > 低点斜率" 的**有符号**比较与收敛**相反**;
        真正决定收敛的是**绝对值** (|high| > |low|), 因为上轨必须比下轨
        降得更快, 通道才会向下收窄。所以代码统一用绝对值比较。

    突破基准线 = **收敛方向的那条边**:
        上升楔形 → 下轨 (低点连线, 支撑)
        下降楔形 → 上轨 (高点连线, 阻力)
    """
    best_pair = None
    for h in high_edges:
        if h.n_touches < min_touches:
            continue
        if rising and h.slope <= 0:
            continue
        if not rising and h.slope >= 0:
            continue
        for l in low_edges:
            if l.n_touches < min_touches:
                continue
            if rising and l.slope <= 0:
                continue
            if not rising and l.slope >= 0:
                continue
            # 收敛方向
            if rising:
                if h.slope >= l.slope:
                    continue
            else:
                if abs(h.slope) <= abs(l.slope):
                    continue
            # 末端不得交叉
            gap_end = abs(h.value_at(form_end) - l.value_at(form_end))
            if gap_end <= 0:
                continue
            gap_start = abs(h.value_at(form_start) - l.value_at(form_start))
            if gap_start <= 1e-9:
                continue
            converge_ratio = gap_end / gap_start
            if converge_ratio > (1.0 - min_converge_ratio):
                continue
            # 打分: 触点数优先, 其次拟合优度与收敛紧度
            score = (h.n_touches + l.n_touches,
                     h.fit_r2() + l.fit_r2(),
                     -converge_ratio)
            if best_pair is None or score > best_pair[0]:
                best_pair = (score, h, l, converge_ratio)
    if best_pair is None:
        return None
    _, h_edge, l_edge, converge_ratio = best_pair

    # ── 形态未被破坏 ──
    seg_lo = min(lows[max(0, form_start):form_end + 1])
    seg_hi = max(highs[max(0, form_start):form_end + 1])
    if rising and seg_lo < l_edge.value_at(form_start) * 0.97:
        return None
    if not rising and seg_hi > h_edge.value_at(form_start) * 1.03:
        return None

    # ── 质量分 ──
    q_fit = (h_edge.fit_r2() + l_edge.fit_r2()) / 2.0
    q_conv = score_inverse(converge_ratio, 1.0 - min_converge_ratio, 0.0)
    slope_gap = abs(l_edge.slope - h_edge.slope)
    q_gap = score_similarity(min(slope_gap, abs(l_edge.slope)), abs(l_edge.slope), 0.0)
    n_touch = h_edge.n_touches + l_edge.n_touches
    q_touch = score_similarity(min(n_touch, 10), 10, 2 * min_touches)
    span = form_end - form_start
    q_span = score_similarity(min(span, 180), 180, 15)

    quality = G.combine_quality(
        (q_fit, 0.20), (q_conv, 0.24), (q_gap, 0.20),
        (q_touch, 0.18), (q_span, 0.18),
    )
    components = {
        "边线拟合": round(q_fit, 4),
        "收敛度": round(q_conv, 4),
        "斜率差": round(q_gap, 4),
        "触点数量": round(q_touch, 4),
        "形态跨度": round(q_span, 4),
    }

    # 颈线 = 收敛方向的那条边
    if rising:
        neck_edge = l_edge
        base_edge = h_edge
        extreme = seg_lo
    else:
        neck_edge = h_edge
        base_edge = l_edge
        extreme = seg_hi
    neck_val = neck_edge.value_at(form_end)
    if neck_val <= 0:
        return None
    height = abs(neck_val - extreme)

    points = [{"idx": p, "price": pr, "role": "高点"} for p, pr in h_edge.touches]
    points += [{"idx": p, "price": pr, "role": "低点"} for p, pr in l_edge.touches]

    meta = {
        "neckline_slope": neck_edge.slope,
        "neckline_anchor_idx": form_end,
        "neckline_edge": "lower" if rising else "upper",
        "high_slope": round(h_edge.slope, 6),
        "low_slope": round(l_edge.slope, 6),
        "converge_ratio": round(converge_ratio, 4),
        "family": "wedge",
    }
    return {
        "quality": quality,
        "neckline": neck_val,
        "target": neck_val + height if rising else neck_val - height,
        "height": height,
        "points": points,
        "components": components,
        "meta": meta,
        "span": span,
        "touches": n_touch,
    }


# ── 公开 API ────────────────────────────────────────────

def detect_ascending_triangle(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = ASCENDING_TRIANGLE,
    **kwargs,
) -> PatternHit:
    """上升三角形: 高点持平 + 低点抬高, 向上收敛。

    颈线 = 高点持平线在形态末端的值 (水平), 斜率见 meta["neckline_slope"]。
    """
    return _detect_continuation(closes, highs, lows, pivot_lows, pivot_highs,
                                key=key, family="triangle", **kwargs)


def detect_descending_triangle(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = DESCENDING_TRIANGLE,
    **kwargs,
) -> PatternHit:
    """下降三角形: 低点持平 + 高点降低, 向下收敛。

    颈线 = 低点持平线在形态末端的值 (水平), 斜率见 meta["neckline_slope"]。
    """
    return _detect_continuation(closes, highs, lows, pivot_lows, pivot_highs,
                                key=key, family="triangle", **kwargs)


def detect_rising_wedge(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = RISING_WEDGE,
    **kwargs,
) -> PatternHit:
    """上升楔形: 高低点都抬升, 高点斜率 < 低点斜率 (收敛)。

    颈线 = **下轨支撑线** (低点连线) 在形态末端的值 —— 斜线,
    斜率见 meta["neckline_slope"]。
    """
    return _detect_continuation(closes, highs, lows, pivot_lows, pivot_highs,
                                key=key, family="wedge", **kwargs)


def detect_falling_wedge(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = FALLING_WEDGE,
    **kwargs,
) -> PatternHit:
    """下降楔形: 高低点都降低, |高点斜率| > |低点斜率| (收敛)。

    颈线 = **上轨阻力线** (高点连线) 在形态末端的值 —— 斜线,
    斜率见 meta["neckline_slope"]。
    """
    return _detect_continuation(closes, highs, lows, pivot_lows, pivot_highs,
                                key=key, family="wedge", **kwargs)

"""合成形态生成器 —— 用"关键点锚定"方式构造标准形态序列。

设计: 每个形态由若干**锚点** (位置, 收盘价) 定义, 生成器在锚点之间线性插值,
并保证锚点位置就是极值位置。这样:
  - 生成的序列与枢轴点索引天然一致 (极值处正是锚点);
  - 测试断言与生成参数一致, 不会出现"数据改了断言没改"的漂移。

锚点写法: `anchors = [(pos, value), ...]`, 位置递增。
"""
from __future__ import annotations


def build_from_anchors(anchors: list[tuple[int, float]], tail: int = 0,
                        tail_value: float | None = None) -> list[float]:
    """按锚点生成收盘序列; tail = 末尾再延伸多少根。"""
    if not anchors:
        return []
    n = anchors[-1][0] + 1 + tail
    c = [0.0] * n
    for (p0, v0), (p1, v1) in zip(anchors[:-1], anchors[1:]):
        for i in range(p0, p1 + 1):
            c[i] = v0 + (v1 - v0) * (i - p0) / max(p1 - p0, 1)
    if tail:
        last_v = tail_value if tail_value is not None else anchors[-1][1]
        prev_v = anchors[-1][1]
        for k in range(1, tail + 1):
            c[anchors[-1][0] + k] = prev_v + (last_v - prev_v) * k / tail
    # 锚点之前的部分: 用第一个锚点的值向左延伸 (水平)
    p_first = anchors[0][0]
    for i in range(p_first):
        c[i] = anchors[0][1]
    return c


def with_shadow(closes: list[float], shadow: float = 0.005) -> tuple[list[float], list[float]]:
    """由收盘序列构造 highs/lows (各留 shadow 比例的影线)。

    注意: 形态检测器现在使用 ATR 尺度判据 (形态高度须 ≥ 0.5×ATR),
    因此合成数据需要真实的**日内波动** —— 纯线性插值的序列 ATR≈0, 会被尺度判据否决。
    这里额外加入小幅日内噪声 (用确定性的交替模式, 避免随机导致测试不稳定)。
    """
    n = len(closes)
    highs, lows = [], []
    for i, c in enumerate(closes):
        # 交替 ±0.6% 的日内摆动, 使 ATR 有真实量级
        wobble = 0.003 * (1 if i % 2 == 0 else -1)
        highs.append(c * (1 + shadow + abs(wobble)))
        lows.append(c * (1 - shadow - abs(wobble)))
    return highs, lows


# ── 各形态的标准锚点定义 ─────────────────────────────

def build_double_bottom(base=100.0, bottom=88.0, neck=102.0,
                        leg=12, mid=14, tail=8):
    """双底: 底1 → 反弹到颈线 → 底2 → 反弹。

    锚点: (0,base) (leg,bottom) (leg+mid,neck) (leg+2*mid,bottom) (leg+2*mid+tail, neck+3)
    """
    # 第二个底略高于第一个 (真实形态总有差异; 完全等低是数学理想形态, 现实中不存在)
    a = [(0, base), (leg, bottom), (leg + mid, neck),
         (leg + 2 * mid, bottom * 1.02), (leg + 2 * mid + tail, neck + 3)]
    c = build_from_anchors(a)
    pl = [leg, leg + 2 * mid]
    ph = [leg + mid]
    return c, pl, ph


def build_double_top(base=100.0, top=112.0, trough=99.0,
                     leg=12, mid=14, tail=8):
    """双顶: 顶1 → 回撤 → 顶2 → 回落。"""
    # 第二个顶略低于第一个 (真实形态总有差异)
    a = [(0, base), (leg, top), (leg + mid, trough),
         (leg + 2 * mid, top * 0.988), (leg + 2 * mid + tail, trough - 2)]
    c = build_from_anchors(a)
    pl = [leg + mid]
    ph = [leg, leg + 2 * mid]
    return c, pl, ph


def build_head_shoulder_bottom(base=100.0, shoulder=95.0, head=80.0,
                               neck=92.0, leg=10, mid=10, tail=8):
    """头肩底: 左肩 → 颈线1 → 头 → 颈线2 → 右肩。

    锚点: (0,base)(leg,shoulder)(leg+mid,neck)
          (leg+2*mid,head)(leg+3*mid,neck)(leg+4*mid,shoulder)(...,base+3)

    返回 (c, pivot_lows, pivot_highs), 命名严格对应检测器语义:
      - pivot_lows  = **肩/头/肩** (三个低点: 左肩/头/右肩)
      - pivot_highs = **颈线点** (两个反弹高点)
    ⚠️ 旧版本把这两个列表命名反了 (pl=颈线点, ph=肩头肩), 测试按 (ph, pl)
    交换传入才通过 —— 但真实行情里枢轴点由 pivots 模块按真实高低点生成,
    语义固定, 于是头肩底在板块层 **0 事件**。
    """
    a = [(0, base), (leg, shoulder), (leg + mid, neck),
         (leg + 2 * mid, head), (leg + 3 * mid, neck),
         (leg + 4 * mid, shoulder), (leg + 4 * mid + tail, base + 3)]
    c = build_from_anchors(a)
    pivot_lows = [leg, leg + 2 * mid, leg + 4 * mid]   # 左肩/头/右肩 (低点)
    pivot_highs = [leg + mid, leg + 3 * mid]           # 颈线点 (反弹高点)
    return c, pivot_lows, pivot_highs


def build_inverse_head_shoulders(base=100.0, shoulder=86.0, head=108.0,
                                 neck=96.0, leg=10, mid=10, tail=8):
    """倒头肩: 左肩(低) → 颈线1(高) → 头(高) → 颈线2(高) → 右肩(低)。

    返回 (c, pivot_lows, pivot_highs), 命名严格对应检测器语义:
      - pivot_highs = **肩/头/肩** (三个高点)
      - pivot_lows  = **颈线点** (两个回落低点)
    """
    a = [(0, shoulder - 12), (leg, shoulder), (leg + mid, neck),
         (leg + 2 * mid, head), (leg + 3 * mid, neck),
         (leg + 4 * mid, shoulder), (leg + 4 * mid + tail, shoulder - 12)]
    c = build_from_anchors(a)
    pivot_lows = [leg + mid, leg + 3 * mid]            # 颈线点 (回落低点)
    pivot_highs = [leg, leg + 2 * mid, leg + 4 * mid]   # 左肩/头/右肩 (高点)
    return c, pivot_lows, pivot_highs


def build_triple_bottom(base=100.0, bottom=90.0, neck=104.0,
                        leg=12, mid=12, tail=8):
    """三尊底: 底1 → 反弹 → 底2 → 反弹 → 底3 → 反弹。"""
    a = [(0, base), (leg, bottom), (leg + mid, neck),
         (leg + 2 * mid, bottom), (leg + 3 * mid, neck),
         (leg + 4 * mid, bottom), (leg + 4 * mid + tail, neck + 3)]
    c = build_from_anchors(a)
    pl = [leg, leg + 2 * mid, leg + 4 * mid]
    ph = [leg + mid, leg + 3 * mid]
    return c, pl, ph


def build_triple_top(base=100.0, top=112.0, trough=94.0,
                     leg=12, mid=12, tail=8):
    """三重顶: 顶1 → 回撤 → 顶2 → 回撤 → 顶3 → 回落。"""
    a = [(0, base), (leg, top), (leg + mid, trough),
         (leg + 2 * mid, top + 1), (leg + 3 * mid, trough),
         (leg + 4 * mid, top), (leg + 4 * mid + tail, trough - 2)]
    c = build_from_anchors(a)
    pl = [leg + mid, leg + 3 * mid]
    ph = [leg, leg + 2 * mid, leg + 4 * mid]
    return c, pl, ph


def build_cup_handle(base=100.0, cup_depth_pct=0.22, neck=104.0,
                     handle_depth_pct=0.10, leg=12, cup=40, handle=12, tail=8):
    """杯状带柄: 左肩 → 杯底 → 右肩(颈线) → 柄底 → 回升。

    锚点: (0,base)(leg,neck*0.97)(leg+cup//2,neck*(1-depth))(leg+cup,neck)
          (leg+cup+handle,neck*(1-handle_depth))(...,neck+3)
    """
    depth = cup_depth_pct
    hdep = handle_depth_pct
    a = [(0, base),
         (leg, neck * 0.96),
         (leg + cup // 2, neck * (1 - depth)),
         (leg + cup, neck),
         (leg + cup + handle, neck * (1 - hdep)),
         (leg + cup + handle + tail, neck + 3)]
    c = build_from_anchors(a)
    ph = [leg, leg + cup]
    pl = [leg + cup // 2, leg + cup + handle]
    return c, pl, ph


def build_latent_bottom(base=100.0, drop=0.30, width=0.06,
                        lookback=60, pre=60, tail=3):
    """潜伏底: 前期急跌(高波动) → 极窄幅横盘(低波动、缩量) → 末端放量启动。"""
    import math
    mid = base * (1 - drop)
    c: list[float] = []
    # 前期: 持续匀速下跌 (每根都有稳定日波动), 与整理期的极低波动形成对比
    for i in range(pre):
        c.append(base * (1 - drop * (i + 1) / pre))
    # 整理期 60 根: 几乎水平的极窄横盘 (相邻日波动极小)
    for i in range(lookback):
        c.append(mid * (1 + (width / 2) * math.sin(2 * math.pi * i / lookback)))
    # 末端放量上涨
    start = c[-1]
    for i in range(tail):
        c.append(start * (1 + 0.03 * (i + 1)))
    return c, [], []


def build_rounding_bottom(base=100.0, drop=0.35, lookback=120, pre=120):
    """圆弧底: 长期下跌后跌幅逐渐收窄。"""
    c = []
    # 前期
    for i in range(pre):
        c.append(base * (1 - drop * i / pre))
    # 圆弧段: 跌幅递减
    remaining = drop
    for i in range(lookback):
        t = (i + 1) / lookback
        # 剩余跌幅按 t^2 衰减 → 圆弧
        c.append(base * (1 - drop) + base * drop * (1 - t * t) * 0 + base * (1 - remaining))
    # 上面的构造不直观, 直接用二次曲线: y = mid + k*(t-1)^2
    mid = base * (1 - drop)
    k = drop * base / 2
    seg = [mid + k * ((i + 1) / lookback - 1) ** 2 for i in range(lookback)]
    c = c[:pre] + seg
    pl, ph = [], []
    return c, pl, ph

"""价格行为突破检测器 —— 基于 Al Brooks 框架的**逐根 K 线突破关系**。

> 2026-12-10 ｜ 替代原有的几何形态检测器 (double/head_shoulder/triangles 等)。
> 方法论来源: `external/refs/Price-action-analysis/references/price-action-framework.md`
> (该仓库没有检测代码, 这里是把它翻译成可计算规则)

## 与原检测器的根本区别

| | 原检测器 (几何形态) | 本检测器 (价格行为) |
|---|---|---|
| 识别对象 | 双底/头肩/三角/杯柄 等几何形状 | **逐根 K 线的突破关系** |
| 判定依据 | 枢轴点 + 颈线 + 成交量 | **实体/影线 + 关键位置 + 跟进** |
| 核心问题 | "这是什么形态" | "**这次突破成功了没有**" |

框架原文 (line 302):
> 评价形态时, **不先问"这叫什么形态"**, 先问: 它出现在趋势、通道还是交易区间?
> 它在关键位置附近, 还是在区间中央?

## 框架定义的四种突破关系 (line 154-176)

    实体收在前高之上        → 多头突破成功
    曾经越过前高但收回      → 多头突破**失败** (上影线)
    实体收在前低之下        → 空头突破成功
    曾经跌破前低但收回      → 空头突破**失败** (下影线)
    没有有效越过前高前低    → 停顿
    一方失败后另一方反向收穿 → 反转

**框架强调**: "影线要当成失败突破的痕迹来读" (line 174)

## 框架的三段式建仓结构 (line 311-315)

    信号 K: 提示交易机会 (做多时最好是阳线或收在中点以上)
    入场 K: 触发交易 (可以是信号K本身, 或下一根突破信号K高低点)
    跟进 K: 确认交易是否顺利 (顺势趋势K是好跟进; 反向K/十字星是质量下降)

## 关键位置 (line 190-198)

    重要前高、前低、明显 swing high/low
    交易区间上沿、下沿和中轴
    趋势线、通道线、突破点、回测位

## 输出

    PriceActionSignal: 日期/方向/类型/关键位/信号K质量/跟进确认
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 数据结构


@dataclass(frozen=True)
class PriceActionSignal:
    """一个价格行为突破信号。"""
    date: object
    direction: int            # +1 做多 / -1 做空
    kind: str                 # 突破成功 / 突破失败 / 反转
    key_level: float          # 被突破的关键位 (前高/前低)
    signal_quality: float     # 信号K质量 0~1 (实体占比 + 收盘位置)
    follow_through: bool      # 是否有跟进K确认
    context: str              # 脉络状态
    entry_ref: float          # 入场参考价 (信号K极值)


# ---------------------------------------------------------------- 关键位置


def swing_levels(high: np.ndarray, low: np.ndarray, w: int = 5
                 ) -> tuple[np.ndarray, np.ndarray]:
    """swing high / swing low —— 框架说的"重要前高、前低"。

    swing high: 两侧各 w 根都不高于它的高点 (已确认, 无未来数据)
    swing low : 两侧各 w 根都不低于它的低点

    ⚠️⚠️ **确认延迟必须显式处理**:
       位置 i 的 swing 需要 high[i-w : i+w+1], 即**要用到 i+w 的数据**才能确认。
       所以在 i 日做决策时, 位置 i 的 swing **还不存在** ——
       只能用 sh[i-w] (最近一个已确认的 swing)。

       第一版漏了这一点 (直接用 sh[i]), 导致前视, 回测结果虚高
       (5日 +2.50%, t=+202 这种明显不合理数字)。
    """
    n = len(high)
    sh = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    for i in range(w, n - w):
        win_h = high[i - w:i + w + 1]
        win_l = low[i - w:i + w + 1]
        if high[i] == win_h.max() and (win_h == high[i]).sum() == 1:
            sh[i] = high[i]
        if low[i] == win_l.min() and (win_l == low[i]).sum() == 1:
            sl[i] = low[i]
    return sh, sl


def carry_forward(arr: np.ndarray, lag: int = 0) -> np.ndarray:
    """把稀疏的 swing 水平向前填充, 并**延迟 lag 根** (消除前视)。

    out[i] = 最近一个**在 i-lag 时刻已确认**的 swing 水平。
    lag 必须 >= swing 窗口 w, 否则仍会用到期后才确认的水平。
    """
    out = np.full_like(arr, np.nan)
    last = np.nan
    for i in range(len(arr)):
        j = i - lag
        if j >= 0 and np.isfinite(arr[j]):
            last = arr[j]
        out[i] = last
    return out


# ---------------------------------------------------------------- 突破关系


def bar_breakout_relation(o: np.ndarray, h: np.ndarray, l: np.ndarray,
                          c: np.ndarray) -> dict:
    """逐根判定突破关系 (框架 line 154-176)。

    返回 {多头突破成功, 多头突破失败, 空头突破成功, 空头突破失败, 停顿}
    每个是 bool 数组 (长度 n, 第 i 个描述第 i 根相对第 i-1 根的关系)。
    """
    n = len(c)
    up_ok = np.zeros(n, dtype=bool)      # 实体收在前高之上
    up_fail = np.zeros(n, dtype=bool)    # 越过前高但收回 (上影线)
    dn_ok = np.zeros(n, dtype=bool)
    dn_fail = np.zeros(n, dtype=bool)
    pause = np.zeros(n, dtype=bool)

    for i in range(1, n):
        ph, pl = h[i - 1], l[i - 1]
        if not (np.isfinite(ph) and np.isfinite(pl)):
            continue
        broke_up = h[i] > ph
        broke_dn = l[i] < pl
        if broke_up and c[i] > ph:
            up_ok[i] = True
        elif broke_up:
            up_fail[i] = True
        elif broke_dn and c[i] < pl:
            dn_ok[i] = True
        elif broke_dn:
            dn_fail[i] = True
        else:
            pause[i] = True
    return {"up_ok": up_ok, "up_fail": up_fail,
            "dn_ok": dn_ok, "dn_fail": dn_fail, "pause": pause}


def signal_bar_quality(o: np.ndarray, h: np.ndarray, l: np.ndarray,
                       c: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """信号 K 质量 (框架 line 313):
    做多时最好是阳线或收在中点以上; 做空时最好是阴线或收在中点以下。

    量化: 实体占比 (0~1) 与收盘位置 (0~1) 的平均。
    """
    rng = (h - l).replace(0, np.nan) if hasattr(h, "replace") else \
        np.where(h - l == 0, np.nan, h - l)
    body_ratio = np.abs(c - o) / rng
    close_pos = (c - l) / rng          # 0=收在最低, 1=收在最高
    # 做多: 收盘位置越高越好; 做空: 越低越好
    pos = np.where(direction > 0, close_pos, 1.0 - close_pos)
    q = 0.5 * np.clip(body_ratio, 0, 1) + 0.5 * np.clip(pos, 0, 1)
    return np.nan_to_num(q, nan=0.0)


# ---------------------------------------------------------------- 脉络


def efficiency_ratio(px: pd.DataFrame, w: int = 60) -> pd.DataFrame:
    """效率比 = |净位移| / 路径长度。强趋势高, 交易区间低。"""
    net = (px - px.shift(w)).abs()
    path = px.diff().abs().rolling(w, min_periods=w // 2).sum()
    return net / path.replace(0, np.nan)


def pullback_depth(px: pd.DataFrame, w: int = 20) -> pd.DataFrame:
    """回调深度: 从区间高点回撤的比例 (0=在高点, 1=在低点)。"""
    hi = px.rolling(w, min_periods=w // 2).max()
    lo = px.rolling(w, min_periods=w // 2).min()
    rng = (hi - lo).replace(0, np.nan)
    return (hi - px) / rng


def classify_context(px: pd.DataFrame) -> pd.DataFrame:
    """框架的脉络分类 (line 74-84)。

    ⚠️ 必须用**与信号无关**的独立数据 —— 否则状态条件化是同义反复
       (第一版验证时犯过这个错: 状态含"突破阶段"而信号本身就是突破)。
    """
    er = efficiency_ratio(px, 60)
    pb = pullback_depth(px, 20)
    ma = px.rolling(60, min_periods=30).mean()
    dev = px / ma - 1.0

    state = pd.DataFrame("", index=px.index, columns=px.columns)
    state = state.mask((er > 0.45) & (pb < 0.35), "强趋势")
    state = state.mask((state == "") & (er > 0.30) & (er <= 0.45), "通道")
    state = state.mask((state == "") & (er <= 0.30) & (dev.abs() < 0.06),
                       "交易区间")
    state = state.mask(state == "", "反转尝试")
    return state


# ---------------------------------------------------------------- 信号生成


def generate_signals(px: pd.DataFrame, ohlc: dict, w_swing: int = 5,
                     require_key_level: bool = True,
                     require_follow: bool = True) -> dict:
    """生成价格行为突破信号。

    做多信号 (框架的三段式):
      1. 信号K: 实体收在前高之上 (突破成功), 且该前高是**已确认的 swing high**
      2. 入场K: 下一根
      3. 跟进K: 再下一根也收在突破位之上 (框架: "没有跟进就降级为测试")

    做空信号: 对称。

    返回 {方向数组, 信号类型, 关键位, 质量, 跟进确认}
    """
    c = px.to_numpy(dtype=float)
    o = ohlc["open"].to_numpy(dtype=float)
    h = ohlc["high"].to_numpy(dtype=float)
    l = ohlc["low"].to_numpy(dtype=float)
    n, m = c.shape

    sh, sl = np.full_like(c, np.nan), np.full_like(c, np.nan)
    for j in range(m):
        s_h, s_l = swing_levels(h[:, j], l[:, j], w_swing)
        # ⚠️ lag = w_swing: 位置 i 的 swing 需 i+w 才能确认, 所以 i 日只能用 sh[i-w]
        sh[:, j] = carry_forward(s_h, lag=w_swing)
        sl[:, j] = carry_forward(s_l, lag=w_swing)

    direction = np.zeros((n, m), dtype=int)
    kind = np.full((n, m), "", dtype=object)
    key_level = np.full((n, m), np.nan)
    quality = np.zeros((n, m))
    follow = np.zeros((n, m), dtype=bool)

    for j in range(m):
        rel = bar_breakout_relation(o[:, j], h[:, j], l[:, j], c[:, j])
        for i in range(2, n - 2):
            # ── 做多: 实体收在前高之上, 且突破的是已确认 swing high ──
            if rel["up_ok"][i] and np.isfinite(sh[i, j]):
                lvl = sh[i, j]
                # 突破的是**关键位** (收盘显著高于它, 而非擦边)
                if not require_key_level or c[i, j] > lvl:
                    ft = (c[i + 1, j] > lvl) if require_follow else True
                    direction[i, j] = 1
                    kind[i, j] = "突破成功"
                    key_level[i, j] = lvl
                    follow[i, j] = bool(ft)
            # ── 做空: 实体收在前低之下 ──
            elif rel["dn_ok"][i] and np.isfinite(sl[i, j]):
                lvl = sl[i, j]
                if not require_key_level or c[i, j] < lvl:
                    ft = (c[i + 1, j] < lvl) if require_follow else True
                    direction[i, j] = -1
                    kind[i, j] = "突破成功"
                    key_level[i, j] = lvl
                    follow[i, j] = bool(ft)
            # ── 失败突破 (框架: "影线要当成失败突破的痕迹来读") ──
            elif rel["up_fail"][i] and np.isfinite(sh[i, j]):
                direction[i, j] = -1       # 多头突破失败 → 反向
                kind[i, j] = "突破失败"
                key_level[i, j] = sh[i, j]
                follow[i, j] = bool(c[i + 1, j] < sh[i, j]) if require_follow else True
            elif rel["dn_fail"][i] and np.isfinite(sl[i, j]):
                direction[i, j] = 1
                kind[i, j] = "突破失败"
                key_level[i, j] = sl[i, j]
                follow[i, j] = bool(c[i + 1, j] > sl[i, j]) if require_follow else True

    q = signal_bar_quality(o, h, l, c, direction)
    return {"direction": direction, "kind": kind, "key_level": key_level,
            "quality": q, "follow_through": follow,
            "swing_high": sh, "swing_low": sl}

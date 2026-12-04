"""颈线突破确认器 —— 形态 v2 的买点判定核心。

v1 的根本问题: 在"形态几何形成日"买入 (此时价格还在底部, 形态未被确认),
导致负 alpha。颈线理论要求:
  - 底部反转形态 (双底/头肩底/三尊底/杯柄): 收盘有效突破颈线 + 放量, 才是买点;
  - 顶部反转形态 (双顶/头肩顶/三重顶): 收盘有效跌破颈线 + (可选)放量, 才是卖点。

本模块对每个已形成 (formed) 的形态, 在其后续 K 线中寻找突破日:
  - 收盘 > 颈线 × (1 + breakout_tol)           (底部突破)
  - 突破日成交量 > 近 20 日均量 × vol_mult       (放量确认)
  - 必须在形态形成后的 max_wait 根内发生          (超时则形态失效)
  - (可选) 突破后回踩不破颈线

输出 BreakoutEvent: 突破日、突破价、形态高度、量度目标、级别。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BreakoutEvent:
    symbol: str
    pattern: str
    scale: str                 # minor / major / grand
    formed_date: object        # 形态几何形成日
    breakout_date: object      # 颈线突破确认日 (真正买点)
    neckline: float
    breakout_price: float
    height: float              # 形态高度 (颈线 - 最深点)
    height_pct: float
    target: float              # 量度目标 = 颈线 + height × target_mult
    volume_ratio: float        # 突破日量 / 近20日均量
    is_volume_confirmed: bool
    # ── 形态可信度 (概率性识别) ──
    # formed_quality: 形态在**突破日之前**的几何可信度 (0~1), 由检测器给出。
    #   这是"形态识别是概率性的"的核心载体 —— 同一个 double_bottom,
    #   两底对称性/颈线水平度/反弹幅度不同, 可信度可以差很多。
    #   必须在**突破发生前**确定, 不能事后用收益反推 (那是过拟合)。
    formed_quality: float = 0.0
    # quality_components: 组成可信度的各分项得分 (用于诊断"这个形态哪里不漂亮"),
    #   例如 {"价差对称": 0.82, "颈线水平": 0.61, "反弹幅度": 0.74}
    quality_components: dict = field(default_factory=dict)
    # confidence: 校准后的**成功概率** (0~1), 由 formed_quality 经
    #   概率校准 (isotonic / 分箱) 映射而来 —— 0.7 表示"历史上这类可信度的
    #   形态, 突破后表现好的比例是 70%"。校准需要样本外拟合, 见
    #   scripts/patterns/confidence_calibration.py
    confidence: float = 0.0
    # confidence_bucket: 校准分箱 (1~5), 便于按档位做统计与筛选
    confidence_bucket: int = 0
    # neckline_at_breakout: **突破当日**的实际颈线价格。
    #   水平颈线下它恒等于 `neckline`; 斜颈线 (中继形态的通道/楔形边)
    #   下, 颈线随时间漂移, 突破判定与量度目标都必须用突破当日的价,
    #   否则会出现"用形态形成时的颈线算目标, 却用漂移后的线判突破"的口径不一致。
    #   该字段始终存在 (向后兼容的新增字段, 默认 None 表示未计算)。
    neckline_at_breakout: float | None = None


# 形态级别对应的参数:
#   left/right  该级别的**枢轴确认窗口** (越大 → 枢轴越少越稳, 形态越"大")
#   min_span/max_span  形态跨度 (根数) 区间
#   target_mult  量度目标倍数
# 参考 precise-patterns 的多时间框架思想: 不同级别用不同枢轴窗口, 而不是
# 用同一套枢轴再事后按跨度贴标签 (那样"级别"只是名不副实的标签)。
SCALE_PARAMS = {
    "minor": dict(left=2, right=3, min_span=10, max_span=30, target_mult=1.0),
    "major": dict(left=3, right=5, min_span=30, max_span=90, target_mult=1.0),
    "grand": dict(left=5, right=8, min_span=90, max_span=250, target_mult=1.25),
}


def infer_scale(span_bars: int) -> str:
    """根据形态跨度 (根数) 推断级别。"""
    if span_bars >= SCALE_PARAMS["grand"]["min_span"]:
        return "grand"
    if span_bars >= SCALE_PARAMS["major"]["min_span"]:
        return "major"
    return "minor"


def scale_of_span(span_bars: int) -> str:
    """按跨度取级别 (与 infer_scale 同义, 保留别名便于调用)。"""
    return infer_scale(span_bars)


def find_breakout(
    *,
    symbol: str,
    pattern: str,
    is_bottom: bool,
    neckline: float,
    extreme: float,
    formed_idx: int,
    closes: list[float],
    highs: list[float],
    lows: list[float],
    volumes: list[float],
    dates: list,
    breakout_tol: float = 0.01,
    vol_mult: float = 1.5,
    max_wait: int = 40,
    vol_window: int = 20,
    formed_quality: float = 0.0,
    quality_components: dict | None = None,
    scale_override: str | None = None,
    neckline_slope: float = 0.0,
    neckline_anchor_idx: int | None = None,
) -> BreakoutEvent | None:
    """在形态形成日之后寻找颈线突破。

    参数
    ----
    formed_idx : 形态最后一个极值点在 closes 中的索引
    closes/highs/lows/volumes/dates : 完整序列 (需包含 formed_idx 之后的K线)
    extreme    : 形态最深点 (底部=最低价, 顶部=最高价), 用于算形态高度
    formed_quality : 形态在突破前就已确定的几何可信度 (0~1)。
               由检测器在形态形成时给出, **必须**早于突破日确定,
               不得用突破后的收益反推 (那是过拟合, 不是可信度)。
    quality_components : 各分项得分, 随事件一起落盘供诊断。

    斜颈线 (中继形态)
    ------------------
    neckline_slope : 颈线**每根 K 线**的价格变动绝对值 (可为负)。
               0.0 = 水平颈线 (默认, 与旧行为逐字一致)。
    neckline_anchor_idx : 斜颈线的**锚点索引**, 即 `neckline` 所对应的那个 bar。
               None = 用 formed_idx (形态形成日), 这时 `neckline` 就是形成日的颈线价。

    突破当日的颈线价 = neckline + neckline_slope × (i − anchor_idx),
    于是水平颈线是斜颈线的特例 (slope=0)。为保证**向后兼容**:
    - 不传新参数时, `line_price` 恒等于 `neckline`, 判定与旧代码逐字相同;
    - `BreakoutEvent.neckline` 仍是**锚点处**的颈线价 (不随突破日漂移),
      突破当日的实际颈线价记在新增字段 `neckline_at_breakout`。
    """
    if neckline is None or neckline <= 0:
        return None
    n = len(closes)
    end = min(n - 1, formed_idx + max_wait)

    # 斜颈线锚点: 默认锚在形态形成日 (formed_idx), 此时 neckline 即该日颈线价。
    anchor_idx = formed_idx if neckline_anchor_idx is None else neckline_anchor_idx

    # 形态高度与级别
    height = abs(neckline - extreme)
    height_pct = height / neckline
    # 形态跨度无法直接得到, 用 formed_idx 到序列起点近似时由调用方传入更准;
    # 这里按高度百分比粗分级 (大形态通常高度也大), 调用方可覆盖 scale。
    # V 形反转等短周期形态由调用方通过 scale_override 指定 minor ——
    # 它们跨度短, 走跨度分级会被 min_span 滤掉。
    scale = scale_override or "major"

    for i in range(formed_idx + 1, end + 1):
        close = closes[i]
        if i >= len(volumes) or not volumes:
            continue

        # 近 vol_window 日均量 (不含当日)
        v_start = max(0, i - vol_window)
        prior_vols = [v for v in volumes[v_start:i] if v and v > 0]
        avg_vol = sum(prior_vols) / len(prior_vols) if prior_vols else 0.0
        vol_ratio = volumes[i] / avg_vol if avg_vol > 0 else 1.0
        vol_ok = vol_ratio >= vol_mult

        # 突破当日的颈线价 (水平颈线时恒等于 neckline)
        line_price = neckline + neckline_slope * (i - anchor_idx)

        if is_bottom:
            # 收盘有效突破颈线
            if close > line_price * (1 + breakout_tol):
                target_mult = SCALE_PARAMS[scale]["target_mult"]
                return BreakoutEvent(
                    symbol=symbol, pattern=pattern, scale=scale,
                    formed_date=dates[formed_idx], breakout_date=dates[i],
                    neckline=neckline, breakout_price=close,
                    height=height, height_pct=height_pct,
                    target=neckline + height * target_mult,
                    volume_ratio=round(vol_ratio, 3),
                    is_volume_confirmed=vol_ok,
                    formed_quality=formed_quality,
                    quality_components=dict(quality_components or {}),
                    neckline_at_breakout=line_price,
                )
        else:
            # 顶部: 收盘有效跌破颈线
            if close < line_price * (1 - breakout_tol):
                target_mult = SCALE_PARAMS[scale]["target_mult"]
                return BreakoutEvent(
                    symbol=symbol, pattern=pattern, scale=scale,
                    formed_date=dates[formed_idx], breakout_date=dates[i],
                    neckline=neckline, breakout_price=close,
                    height=height, height_pct=height_pct,
                    target=neckline - height * target_mult,
                    volume_ratio=round(vol_ratio, 3),
                    is_volume_confirmed=vol_ok,
                    formed_quality=formed_quality,
                    quality_components=dict(quality_components or {}),
                    neckline_at_breakout=line_price,
                )
    return None

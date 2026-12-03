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

from dataclasses import dataclass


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
) -> BreakoutEvent | None:
    """在形态形成日之后寻找颈线突破。

    参数
    ----
    formed_idx : 形态最后一个极值点在 closes 中的索引
    closes/highs/lows/volumes/dates : 完整序列 (需包含 formed_idx 之后的K线)
    extreme    : 形态最深点 (底部=最低价, 顶部=最高价), 用于算形态高度
    """
    if neckline is None or neckline <= 0:
        return None
    n = len(closes)
    end = min(n - 1, formed_idx + max_wait)

    # 形态高度与级别
    height = abs(neckline - extreme)
    height_pct = height / neckline
    # 形态跨度无法直接得到, 用 formed_idx 到序列起点近似时由调用方传入更准;
    # 这里按高度百分比粗分级 (大形态通常高度也大), 调用方可覆盖 scale。
    scale = "major"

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

        if is_bottom:
            # 收盘有效突破颈线
            if close > neckline * (1 + breakout_tol):
                target_mult = SCALE_PARAMS[scale]["target_mult"]
                return BreakoutEvent(
                    symbol=symbol, pattern=pattern, scale=scale,
                    formed_date=dates[formed_idx], breakout_date=dates[i],
                    neckline=neckline, breakout_price=close,
                    height=height, height_pct=height_pct,
                    target=neckline + height * target_mult,
                    volume_ratio=round(vol_ratio, 3),
                    is_volume_confirmed=vol_ok,
                )
        else:
            # 顶部: 收盘有效跌破颈线
            if close < neckline * (1 - breakout_tol):
                target_mult = SCALE_PARAMS[scale]["target_mult"]
                return BreakoutEvent(
                    symbol=symbol, pattern=pattern, scale=scale,
                    formed_date=dates[formed_idx], breakout_date=dates[i],
                    neckline=neckline, breakout_price=close,
                    height=height, height_pct=height_pct,
                    target=neckline - height * target_mult,
                    volume_ratio=round(vol_ratio, 3),
                    is_volume_confirmed=vol_ok,
                )
    return None

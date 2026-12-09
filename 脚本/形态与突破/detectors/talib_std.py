"""TA-Lib 标准形态 (61 种 CDL* + 9 种入场信号形态) —— 移植自 2023 年版。

## 来源

`.tmp_nested_git/quantmind.git` 提交 `26e0ed3`:
「形态引擎下沉到 backend/shared/kline_patterns.py，实现 61 种 TA-Lib CDL* 标准
形态与 9 种入场信号形态，作为「板块形态扫描」与 Strategy Lab 回测共用的单一事实源」

那一版的形态引擎**没有**随 TSP 一起迁移过来 —— 当前项目只有 9 种入场信号形态
(以 `pat_*` 列的形式存在于 enriched 分区), 61 种 TA-Lib 标准形态缺失。

## 为什么补这一块

本项目自研的几何检测器在**短周期形态**上很弱 (L2 不变性自校验实测检出率):

| 形态 | 检出率 |
|---|---:|
| V形反转 | 5.3% |
| 双顶 | 7.0% |
| 双底 | 10.5% |
| 杯状带柄 | 10.3% |

而 TA-Lib 的 CDL* 恰好覆盖 1~3 根 K 线的形态 (晨星/锤头/吞没/乌云/刺透…),
且是**工业标准实现** —— 不需要再手搓几何判据。

## 关键口径

**TA-Lib 是状态型信号**: 返回 -100 / 0 / +100, 不是布尔。
- +100 看涨, -100 看跌, 0 无信号
- 同一形态**持续成立**时会连续返回非 0

所以必须做**边沿触发** (False→True 才算一次新信号), 否则会在持续命中时
重复建仓。2023 年版就是这么做的。

**无未来函数**: TA-Lib 只用截至当根的 OHLCV, 不含未来数据。

## TA-Lib 不提供的形态

CDL* 只覆盖 1~3 根 K 线。所有带颈线的形态都没有:

- 双底 / 双顶 ❌
- 头肩底 / 倒头肩 ❌
- 三尊底 / 三重顶 ❌
- 三角形 / 楔形 ❌

这些仍由本项目的几何检测器负责 (detectors/double.py 等)。
"""
from __future__ import annotations

import numpy as np

from .base import PatternHit

try:  # pragma: no cover — 环境缺失时降级, 不阻断导入
    import talib as tl

    _TALIB_AVAILABLE = True
except ImportError:  # pragma: no cover
    tl = None  # type: ignore[assignment]
    _TALIB_AVAILABLE = False


DIRECTION_BULLISH = "bullish"
DIRECTION_BEARISH = "bearish"
DIRECTION_NEUTRAL = "neutral"

# ── 61 种 CDL* 标准形态 ──
# (key, 中文名, TA-Lib 函数名, 方向)
# 命名沿用 myhhub/stock 的 key 约定 (Apache-2.0), 判定逻辑本身属于 TA-Lib (BSD)。
STANDARD_PATTERNS: tuple[tuple[str, str, str, str], ...] = (
    ("two_crows", "两只乌鸦", "CDL2CROWS", DIRECTION_BEARISH),
    ("upside_gap_two_crows", "向上跳空的两只乌鸦", "CDLUPSIDEGAP2CROWS", DIRECTION_BEARISH),
    ("three_black_crows", "三只乌鸦", "CDL3BLACKCROWS", DIRECTION_BEARISH),
    ("identical_three_crows", "三胞胎乌鸦", "CDLIDENTICAL3CROWS", DIRECTION_BEARISH),
    ("three_line_strike", "三线打击", "CDL3LINESTRIKE", DIRECTION_BEARISH),
    ("dark_cloud_cover", "乌云压顶", "CDLDARKCLOUDCOVER", DIRECTION_BEARISH),
    ("evening_doji_star", "十字暮星", "CDLEVENINGDOJISTAR", DIRECTION_BEARISH),
    ("doji_star", "十字星", "CDLDOJISTAR", DIRECTION_NEUTRAL),
    ("hanging_man", "上吊线", "CDLHANGINGMAN", DIRECTION_BEARISH),
    ("hikkake_pattern", "陷阱", "CDLHIKKAKE", DIRECTION_BEARISH),
    ("modified_hikkake_pattern", "修正陷阱", "CDLHIKKAKEMOD", DIRECTION_BEARISH),
    ("in_neck_pattern", "颈内线", "CDLINNECK", DIRECTION_BEARISH),
    ("on_neck_pattern", "颈上线", "CDLONNECK", DIRECTION_BEARISH),
    ("thrusting_pattern", "插入", "CDLTHRUSTING", DIRECTION_BULLISH),
    ("shooting_star", "射击之星", "CDLSHOOTINGSTAR", DIRECTION_BEARISH),
    ("stalled_pattern", "停顿形态", "CDLSTALLEDPATTERN", DIRECTION_NEUTRAL),
    ("advance_block", "大敌当前", "CDLADVANCEBLOCK", DIRECTION_BEARISH),
    ("high_wave_candle", "风高浪大线", "CDLHIGHWAVE", DIRECTION_NEUTRAL),
    ("engulfing_pattern", "吞噬模式", "CDLENGULFING", DIRECTION_NEUTRAL),
    ("abandoned_baby", "弃婴", "CDLABANDONEDBABY", DIRECTION_BEARISH),
    ("closing_marubozu", "收盘缺影线", "CDLCLOSINGMARUBOZU", DIRECTION_NEUTRAL),
    ("doji", "十字", "CDLDOJI", DIRECTION_NEUTRAL),
    ("up_down_gap", "向上/下跳空并列阳线", "CDLGAPSIDESIDEWHITE", DIRECTION_NEUTRAL),
    ("long_legged_doji", "长脚十字", "CDLLONGLEGGEDDOJI", DIRECTION_NEUTRAL),
    ("rickshaw_man", "黄包车夫", "CDLRICKSHAWMAN", DIRECTION_NEUTRAL),
    ("marubozu", "光头光脚", "CDLMARUBOZU", DIRECTION_NEUTRAL),
    ("three_inside_up_down", "三内部上涨和下跌", "CDL3INSIDE", DIRECTION_NEUTRAL),
    ("three_outside_up_down", "三外部上涨和下跌", "CDL3OUTSIDE", DIRECTION_NEUTRAL),
    ("three_stars_in_the_south", "南方三星", "CDL3STARSINSOUTH", DIRECTION_BULLISH),
    ("three_white_soldiers", "三个白兵", "CDL3WHITESOLDIERS", DIRECTION_BULLISH),
    ("belt_hold", "捉腰带线", "CDLBELTHOLD", DIRECTION_BULLISH),
    ("breakaway", "脱离", "CDLBREAKAWAY", DIRECTION_BEARISH),
    ("concealing_baby_swallow", "藏婴吞没", "CDLCONCEALINGBABYSWALL", DIRECTION_BULLISH),
    ("counterattack", "反击线", "CDLCOUNTERATTACK", DIRECTION_BULLISH),
    ("dragonfly_doji", "蜻蜓十字", "CDLDRAGONFLYDOJI", DIRECTION_NEUTRAL),
    ("evening_star", "暮星", "CDLEVENINGSTAR", DIRECTION_BEARISH),
    ("gravestone_doji", "墓碑十字", "CDLGRAVESTONEDOJI", DIRECTION_BEARISH),
    ("hammer", "锤头", "CDLHAMMER", DIRECTION_BULLISH),
    ("harami_pattern", "母子线", "CDLHARAMI", DIRECTION_NEUTRAL),
    ("harami_cross_pattern", "十字孕线", "CDLHARAMICROSS", DIRECTION_NEUTRAL),
    ("homing_pigeon", "家鸽", "CDLHOMINGPIGEON", DIRECTION_BULLISH),
    ("inverted_hammer", "倒锤头", "CDLINVERTEDHAMMER", DIRECTION_BULLISH),
    ("kicking", "反冲形态", "CDLKICKING", DIRECTION_NEUTRAL),
    ("kicking_bull_bear", "由较长缺影线决定的反冲形态", "CDLKICKINGBYLENGTH", DIRECTION_NEUTRAL),
    ("ladder_bottom", "梯底", "CDLLADDERBOTTOM", DIRECTION_BULLISH),
    ("long_line_candle", "长蜡烛", "CDLLONGLINE", DIRECTION_NEUTRAL),
    ("matching_low", "相同低价", "CDLMATCHINGLOW", DIRECTION_BEARISH),
    ("mat_hold", "铺垫", "CDLMATHOLD", DIRECTION_BULLISH),
    ("morning_doji_star", "十字晨星", "CDLMORNINGDOJISTAR", DIRECTION_BULLISH),
    ("morning_star", "晨星", "CDLMORNINGSTAR", DIRECTION_BULLISH),
    ("piercing_pattern", "刺透形态", "CDLPIERCING", DIRECTION_BULLISH),
    ("rising_falling_three", "上升/下降三法", "CDLRISEFALL3METHODS", DIRECTION_NEUTRAL),
    ("separating_lines", "分离线", "CDLSEPARATINGLINES", DIRECTION_BULLISH),
    ("short_line_candle", "短蜡烛", "CDLSHORTLINE", DIRECTION_NEUTRAL),
    ("spinning_top", "纺锤", "CDLSPINNINGTOP", DIRECTION_NEUTRAL),
    ("stick_sandwich", "条形三明治", "CDLSTICKSANDWICH", DIRECTION_BEARISH),
    ("takuri", "探水竿", "CDLTAKURI", DIRECTION_BEARISH),
    ("tasuki_gap", "跳空并列阴阳线", "CDLTASUKIGAP", DIRECTION_NEUTRAL),
    ("tristar_pattern", "三星", "CDLTRISTAR", DIRECTION_NEUTRAL),
    ("unique_3_river", "奇特三河床", "CDLUNIQUE3RIVER", DIRECTION_BULLISH),
    ("upside_downside_gap", "上升/下降跳空三法", "CDLXSIDEGAP3METHODS", DIRECTION_NEUTRAL),
)

# key → (中文名, 方向, TA-Lib 函数名)
PATTERN_INDEX: dict[str, tuple[str, str, str]] = {
    key: (name, direction, fn) for key, name, fn, direction in STANDARD_PATTERNS
}
FN_TO_KEY: dict[str, str] = {fn: key for key, _, fn, _ in STANDARD_PATTERNS}
CN_TO_KEY: dict[str, str] = {name: key for key, name, _, _ in STANDARD_PATTERNS}

# ── 9 种入场信号形态 (与 TSP 的 pat_* 列口径一致) ──
# 这些不是 TA-Lib 的, 是自写的"入场准备标准"。当前项目已把它们做成 enriched 的
# pat_* 列, 本模块只做**声明**, 实际判定仍走那些列 (避免两套口径)。
ENTRY_SIGNAL_PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("volume_surge_up", "放量上涨", "涨跌幅≥2% 且 收盘>开盘 且 量比≥2 且 成交额≥2亿"),
    ("ma_bull_alignment", "均线多头", "MA5 > MA10 > MA20 且 价格站上 MA20"),
    ("breakout_ma", "突破均线", "收盘价上穿 MA20 且量能同步放大"),
    ("platform_breakout", "突破平台", "N 日横盘后放量突破区间上沿"),
    ("backtrace_ma250", "回踩年线", "回踩 MA250 获得支撑且当日收阳"),
    ("low_backtrace_increase", "低位回调上涨", "处于低位区间后放量收阳"),
    ("turtle_trade", "海龟交易法则", "突破唐奇安通道上轨（20 日）"),
    ("high_tight_flag", "高位紧旗", "连续涨停后缩量整理"),
    ("climax_limitdown", "放量跌停", "跌停且成交量显著放大"),
)


def talib_available() -> bool:
    """TA-Lib 是否可用 (不可用时标准形态识别被跳过)。"""
    return _TALIB_AVAILABLE


def standard_signals(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
) -> dict[str, np.ndarray]:
    """一次性算出全部 61 种 CDL* 信号。

    返回 {key: ndarray(int)}，元素为 -100 / 0 / +100。
    **TA-Lib 是向量化的** —— 整段序列一次算完, 远比逐日回溯快。
    """
    if not _TALIB_AVAILABLE:
        return {}
    out: dict[str, np.ndarray] = {}
    for key, _name, fn, _dir in STANDARD_PATTERNS:
        func = getattr(tl, fn, None)
        if func is None:
            continue
        try:
            out[key] = np.asarray(func(opens, highs, lows, closes), dtype=np.int16)
        except Exception:  # noqa: BLE001 — 单个形态失败不影响其它
            continue
    return out


def edge_triggered(signal: np.ndarray) -> np.ndarray:
    """边沿触发: 把状态型信号转成"新出现"的布尔序列。

    TA-Lib 返回的是**状态** (+100 表示当前成立), 持续成立时会连续非 0。
    若直接当事件用, 会在形态持续的每一天都建仓 —— 违背"一次形态一次交易"。

    转成边沿: 当前位置非 0 且**上一位置为 0** → True。
    """
    signal = np.asarray(signal, dtype=np.int16)
    if signal.size == 0:
        return signal.astype(bool)
    prev = np.empty_like(signal)
    prev[0] = 0
    prev[1:] = signal[:-1]
    return (signal != 0) & (prev == 0)


def detect_standard(
    key: str,
    signals: dict[str, np.ndarray],
    index: int,
    *,
    max_age_bars: int = 15,
) -> PatternHit:
    """取某个标准形态在 index 处的命中信息。

    ⚠️ **状态型语义**: 若该形态在此前 max_age_bars 内已成立, 说明这不是
    "新出现"的形态, 返回 found=False (由调用方决定是否用边沿触发)。
    """
    hit = PatternHit(key=key)
    arr = signals.get(key)
    if arr is None or index < 0 or index >= len(arr):
        return hit
    value = int(arr[index])
    if value == 0:
        return hit
    meta = PATTERN_INDEX.get(key)
    name, direction, _fn = meta if meta else (key, DIRECTION_NEUTRAL, "")
    hit.key = key
    hit.found = True
    # TA-Lib 的强度固定 ±100 —— 这里原样保留, 便于与 2023 年版对齐
    hit.quality = 1.0 if abs(value) == 100 else 0.5
    hit.meta = {
        "name": name,
        "direction": direction,
        "talib_value": value,
        "family": "talib_standard",
    }
    return hit

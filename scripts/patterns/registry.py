"""形态注册表 —— 所有形态检测器的单一事实源。

与 TSP `indicators/patterns.py` 的元数据风格一致, 供扫描器、因子注册表、
回测 REQUIRED_FEATURES 统一引用。
"""
from __future__ import annotations

from dataclasses import dataclass

from .detectors.base import (
    CUP_HANDLE, DOUBLE_BOTTOM, DOUBLE_TOP, HEAD_SHOULDER_BOTTOM,
    INVERSE_HEAD_SHOULDER, LATENT_BOTTOM, ROUNDING_BOTTOM, ROUNDING_TOP,
    TRIPLE_BOTTOM, TRIPLE_TOP, DIRECTION, NAMES,
)


@dataclass(frozen=True)
class PatternSpec:
    key: str
    name: str
    direction: str       # "bottom" 底部反转 / "top" 顶部反转
    family: str          # geometric(几何枢轴) / statistical(纯统计)
    needs_volume: bool
    desc: str


SPECS: tuple[PatternSpec, ...] = (
    PatternSpec(DOUBLE_BOTTOM, NAMES[DOUBLE_BOTTOM], "bottom", "geometric", False,
                "两个近似等低的底 + 中间显著反弹, 颈线为中间反弹高点"),
    PatternSpec(DOUBLE_TOP, NAMES[DOUBLE_TOP], "top", "geometric", False,
                "两个近似等高的顶 + 中间显著回撤"),
    PatternSpec(HEAD_SHOULDER_BOTTOM, NAMES[HEAD_SHOULDER_BOTTOM], "bottom", "geometric", False,
                "左肩-头(最低)-右肩, 两颈线点构成水平颈线"),
    PatternSpec(INVERSE_HEAD_SHOULDER, NAMES[INVERSE_HEAD_SHOULDER], "top", "geometric", False,
                "反马鞍: 左肩-头(最高)-右肩, 顶部反转"),
    PatternSpec(TRIPLE_BOTTOM, NAMES[TRIPLE_BOTTOM], "bottom", "geometric", False,
                "三个近似等低的底 + 两次反弹"),
    PatternSpec(TRIPLE_TOP, NAMES[TRIPLE_TOP], "top", "geometric", False,
                "三个近似等高的顶 + 两次回撤"),
    PatternSpec(CUP_HANDLE, NAMES[CUP_HANDLE], "bottom", "geometric", False,
                "U形杯身(圆弧) + 右肩后浅幅回撤柄"),
    PatternSpec(ROUNDING_BOTTOM, NAMES[ROUNDING_BOTTOM], "bottom", "statistical", True,
                "长期圆弧形底部, 跌幅逐渐收窄, 量能萎缩"),
    PatternSpec(ROUNDING_TOP, NAMES[ROUNDING_TOP], "top", "statistical", True,
                "长期圆弧形顶部"),
    PatternSpec(LATENT_BOTTOM, NAMES[LATENT_BOTTOM], "bottom", "statistical", True,
                "急跌后极窄幅缩量横盘(庄家收集筹码), 末端放量启动"),
)

REGISTRY: dict[str, PatternSpec] = {s.key: s for s in SPECS}

# 哪些形态需要成交量列
VOLUME_KEYS = frozenset(s.key for s in SPECS if s.needs_volume)

# 底部形态 / 顶部形态分组
BOTTOM_KEYS = tuple(s.key for s in SPECS if s.direction == "bottom")
TOP_KEYS = tuple(s.key for s in SPECS if s.direction == "top")

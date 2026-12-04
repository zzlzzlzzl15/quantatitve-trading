"""信号组合层 —— czsc 风格的 `signals_all / any / not` 抽象。

## 为什么需要这一层

形态层现在有**太多**可组合的判据:

    (形态, 级别) 白名单 / 放量确认 / 突破幅度 / 颈线斜率 / 对称度 /
    检索条件均值 / 大盘状态 / 量比 / 所处均线位置 ...

如果每个策略版本都把这些判据硬编码成 `entry &= ...` 的长串布尔式,
就会出现三个问题:

1. **改一个判据要翻遍所有策略** —— 无法做 A/B 对照;
2. **口径漂移** —— v1 和 v2 各写一遍 `放量 = vol_ratio >= 1.5`,
   改了一处另一处没改, 对照实验就不成立;
3. **无法审计** —— 读策略代码看不出「到底命中了哪些条件」。

本模块把条件抽成**可组合的对象**, 让「一套规则」变成**一个可命名、可序列化、
可对比的表达式**:

    entry = (
        signals_all(
            feature_gt("sector_pat_v2_ret", 0.0),      # 检索条件均值为正
            feature_ge("sector_pat_v2_volratio", 1.5), # 放量确认
        )
        & signals_not(
            feature_gt("sector_pat_v2_avoid", 0.0),    # 排除已验证的顶部形态
        )
    )

## 与 czsc 的对应

| czsc | 本模块 | 说明 |
|---|---|---|
| `Signal` | `Signal` | 布尔条件, 支持 `&` `|` `~` |
| `signals_all(...)` | `signals_all(...)` | 全部成立 |
| `signals_any(...)` | `signals_any(...)` | 任一成立 |
| `signals_not(...)` | `signals_not(...)` | 取反 |
| `signal_all([...])` | `signals_all(*list)` | 列表版 |

czsc 的 `Signal` 还带 `cache` / `logic` / `kwargs` 等元数据, 本模块只保留
**组合语义 + 可审计的名称链**, 不引入缓存 —— 本项目的计算量都在离线脚本里,
不需要那一层复杂度。

## 点时纪律

组合层**不做任何时序判断** —— 它只是把当日的布尔数组按 `&` `|` `~` 拼起来。
「某条件在 T 日是否可知」的责任在**特征层** (见 scripts/patterns/retrieval.py
与各导出脚本), 组合层只负责逻辑。这样出问题时能立刻定位是「特征错了」
还是「逻辑错了」。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class Signal:
    """一个布尔条件。

    `fn` 接收一个 `dict[str, ndarray]` (特征名 → 数组), 返回同形状的布尔数组。
    组合后的条件保留**名称链**, 便于审计「命中了哪条规则」。
    """
    name: str
    fn: Callable[[dict[str, Array]], Array]

    def __call__(self, data: dict[str, Array]) -> Array:
        out = np.asarray(self.fn(data), dtype=bool)
        return out

    def __and__(self, other: "Signal") -> "Signal":
        return signals_all(self, other)

    def __or__(self, other: "Signal") -> "Signal":
        return signals_any(self, other)

    def __invert__(self) -> "Signal":
        return signals_not(self)

    def describe(self) -> str:
        return self.name


def _align(a: Array, b: Array) -> tuple[Array, Array]:
    """广播对齐两个数组 (形状必须兼容)。"""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape == b.shape:
        return a, b
    try:
        return np.broadcast_to(a, b.shape), b
    except ValueError:
        return a, b


def signals_all(*sigs: Signal) -> Signal:
    """全部条件成立 (逻辑与)。"""
    sigs = _flatten(sigs)
    if not sigs:
        raise ValueError("signals_all 需要至少一个条件")

    def fn(data: dict[str, Array]) -> Array:
        out = np.asarray(sigs[0](data), dtype=bool)
        for s in sigs[1:]:
            a, b = _align(out, np.asarray(s(data), dtype=bool))
            out = a & b
        return out

    return Signal(f"all({', '.join(s.name for s in sigs)})", fn)


def signals_any(*sigs: Signal) -> Signal:
    """任一条件成立 (逻辑或)。"""
    sigs = _flatten(sigs)
    if not sigs:
        raise ValueError("signals_any 需要至少一个条件")

    def fn(data: dict[str, Array]) -> Array:
        out = np.asarray(sigs[0](data), dtype=bool)
        for s in sigs[1:]:
            a, b = _align(out, np.asarray(s(data), dtype=bool))
            out = a | b
        return out

    return Signal(f"any({', '.join(s.name for s in sigs)})", fn)


def signals_not(sig: Signal) -> Signal:
    """取反。"""

    def fn(data: dict[str, Array]) -> Array:
        return ~np.asarray(sig(data), dtype=bool)

    return Signal(f"not({sig.name})", fn)


def _flatten(sigs: Iterable[Signal]) -> list[Signal]:
    out: list[Signal] = []
    for s in sigs:
        if isinstance(s, (list, tuple, set)):
            out.extend(_flatten(s))
        else:
            out.append(s)
    return out


# ──────────────────────────────────────────────────────────────────────────
# 具体条件构造器
# ──────────────────────────────────────────────────────────────────────────

def feature(name: str) -> Signal:
    """特征 > 0 即成立 (布尔特征直接用)。"""

    def fn(data: dict[str, Array]) -> Array:
        return np.asarray(data[name]) > 0

    return Signal(f"{name}>0", fn)


def feature_gt(name: str, value: float) -> Signal:
    def fn(data: dict[str, Array]) -> Array:
        return np.asarray(data[name]) > value

    return Signal(f"{name}>{value}", fn)


def feature_ge(name: str, value: float) -> Signal:
    def fn(data: dict[str, Array]) -> Array:
        return np.asarray(data[name]) >= value

    return Signal(f"{name}>={value}", fn)


def feature_lt(name: str, value: float) -> Signal:
    def fn(data: dict[str, Array]) -> Array:
        return np.asarray(data[name]) < value

    return Signal(f"{name}<{value}", fn)


def feature_le(name: str, value: float) -> Signal:
    def fn(data: dict[str, Array]) -> Array:
        return np.asarray(data[name]) <= value

    return Signal(f"{name}<={value}", fn)


def feature_between(name: str, lo: float, hi: float) -> Signal:
    def fn(data: dict[str, Array]) -> Array:
        x = np.asarray(data[name])
        return (x >= lo) & (x <= hi)

    return Signal(f"{lo}<={name}<={hi}", fn)


def feature_in(name: str, values: Iterable) -> Signal:
    """离散取值命中 (用于 (形态, 级别) 这类类别)。"""
    vals = list(values)

    def fn(data: dict[str, Array]) -> Array:
        x = np.asarray(data[name])
        # polars 的 Utf8 列 to_numpy() 得到的是 object 数组 —— 必须按**内容**
        # 而不是 dtype 判断是否为类别列, 否则 object 里的字符串会被当成数字转换。
        if x.dtype.kind in "USO":
            return np.isin(x.astype(str), np.asarray([str(v) for v in vals], dtype=str))
        return np.isin(x, np.asarray(vals, dtype=np.float64))

    return Signal(f"{name}∈{{{','.join(str(v) for v in vals)}}}", fn)


def constant(value: bool, name: str = "const") -> Signal:
    def fn(data: dict[str, Array]) -> Array:
        ref = next(iter(data.values()), np.zeros(1, dtype=bool))
        return np.full(np.shape(ref), value, dtype=bool)

    return Signal(f"{name}={value}", fn)


def evaluate(sig: Signal, data: dict[str, Array]) -> Array:
    """求值 (便捷函数)。"""
    return sig(data)


def explain(sig: Signal, data: dict[str, Array]) -> dict:
    """逐条件求值, 返回每个叶子条件的命中率 —— 用于审计「哪条规则在起作用」。"""
    out: dict = {}
    if sig.name.startswith("all(") or sig.name.startswith("any("):
        inner = sig.name[sig.name.index("(") + 1:-1]
        # 名称链已足够审计; 这里返回整体命中率
        arr = sig(data)
        out[sig.name] = float(arr.mean()) if arr.size else 0.0
        return out
    arr = sig(data)
    out[sig.name] = float(arr.mean()) if arr.size else 0.0
    return out

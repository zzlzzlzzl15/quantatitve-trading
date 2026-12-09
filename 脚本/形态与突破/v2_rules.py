"""v2 形态规则集 —— 用 `signal_ops` 的组合抽象把「一套规则」变成一个命名对象。

## 为什么要有这一层

v1 的规则散落在三处: `signal_scorecard.py` (白名单常量)、
`export_sector_signal.py` (拼装逻辑)、`e2e_backtest.py` (消费逻辑)。
想换一个判据就得同时改三处, 而且很容易出现「研究口径与生产口径不一致」。

v2 把规则集中到这里, 用 `signal_ops.Signal` 的 `&` / `|` / `~` 表达,
**每套规则有名字、有出处、可以被 A/B 对照**。

## 规则集清单

| 名字 | 含义 | 用途 |
|---|---|---|
| `entry_walkforward` | 底部突破 **且** (形态, 级别) 在**当年**的 walk-forward 买入白名单里 | v2 默认买点 |
| `exit_walkforward` | 顶部跌破 **且** (形态, 级别) 在**当年**的 walk-forward 回避集合里 | v2 离场 |
| `entry_any` | 任意底部突破 (宽召回, 不过白名单) | 召回层上限 / 对照组 |
| `exit_any` | 任意顶部跌破 | 召回层上限 / 对照组 |
| `entry_volume_confirmed` | 任意底部突破 **且** 放量确认 | 「放量突破」这条实证结论的规则化 |

## 点时纪律

`entry_walkforward` / `exit_walkforward` 的白名单是**按年**查的:
2024 年的信号只看 2023 年及之前挖出来的白名单, 2025 年的只看 2024 年及之前 ——
所以这些规则**本身就是样本外的**。这正是 v1 信号表最大的缺陷
(v1 用的是全样本白名单, 端到端 +21.19% 在 walk-forward 下变成 -9.27%)。

用法:
    from quantlab.patterns.v2_rules import ENTRY_WALKFORWARD, evaluate_rules
    hit = evaluate_rules(ENTRY_WALKFORWARD, frame, yearly_whitelists)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.patterns.signal_ops import (  # noqa: E402
    Signal, feature_in, feature_gt, signals_all, signals_any, signals_not,
)


# ──────────────────────────────────────────────────────────────────────────
# 基础条件
# ──────────────────────────────────────────────────────────────────────────

def is_bottom() -> Signal:
    return feature_in("direction", ("bottom",))


def is_top() -> Signal:
    return feature_in("direction", ("top",))


def volume_confirmed() -> Signal:
    return feature_gt("volume_confirmed", 0.5)


def in_buy_whitelist(whitelist: dict[str, set[str]]) -> Signal:
    """当年白名单成员 (按事件所在年份查表)。"""

    def fn(data: dict[str, np.ndarray]) -> np.ndarray:
        keys = np.asarray(data["pkey"])
        years = np.asarray(data["year"])
        out = np.zeros(keys.shape, dtype=bool)
        for i, (k, y) in enumerate(zip(keys, years)):
            out[i] = str(k) in whitelist.get(str(y), set())
        return out

    return Signal("in_buy_whitelist", fn)


def in_avoid_whitelist(whitelist: dict[str, set[str]]) -> Signal:
    def fn(data: dict[str, np.ndarray]) -> np.ndarray:
        keys = np.asarray(data["pkey"])
        years = np.asarray(data["year"])
        out = np.zeros(keys.shape, dtype=bool)
        for i, (k, y) in enumerate(zip(keys, years)):
            out[i] = str(k) in whitelist.get(str(y), set())
        return out

    return Signal("in_avoid_whitelist", fn)


# ──────────────────────────────────────────────────────────────────────────
# 规则集 (需要白名单才能实例化的, 用工厂函数)
# ──────────────────────────────────────────────────────────────────────────

def entry_walkforward(whitelist: dict[str, set[str]]) -> Signal:
    """底部突破 + 当年 walk-forward 买入白名单。"""
    return signals_all(is_bottom(), in_buy_whitelist(whitelist))


def exit_walkforward(whitelist: dict[str, set[str]]) -> Signal:
    """顶部跌破 + 当年 walk-forward 回避集合。"""
    return signals_all(is_top(), in_avoid_whitelist(whitelist))


ENTRY_ANY: Signal = signals_all(is_bottom())
EXIT_ANY: Signal = signals_all(is_top())
ENTRY_VOLUME_CONFIRMED: Signal = signals_all(is_bottom(), volume_confirmed())


# ──────────────────────────────────────────────────────────────────────────
# 求值
# ──────────────────────────────────────────────────────────────────────────

def frame_to_data(frame: pl.DataFrame) -> dict[str, np.ndarray]:
    """事件表 → signal_ops 用的特征字典。"""
    data: dict[str, np.ndarray] = {}
    for col in ("direction", "pattern", "scale", "pkey", "year",
                "volume_confirmed", "shape_score"):
        if col in frame.columns:
            data[col] = frame[col].to_numpy()
    if "pkey" not in data and {"pattern", "scale"} <= set(frame.columns):
        data["pkey"] = np.asarray(
            [f"{p}|{s}" for p, s in zip(frame["pattern"].to_list(),
                                       frame["scale"].to_list())])
    if "year" not in data and "breakout_date" in frame.columns:
        data["year"] = frame["breakout_date"].dt.year().cast(pl.Utf8).to_numpy()
    return data


def evaluate_rules(rule: Signal, frame: pl.DataFrame) -> np.ndarray:
    """在事件表上求值一条规则, 返回布尔数组。"""
    return rule(frame_to_data(frame))


def rule_report(rules: dict[str, Signal], frame: pl.DataFrame) -> dict[str, dict]:
    """逐条规则求值并给出命中率 (审计用)。"""
    data = frame_to_data(frame)
    out: dict[str, dict] = {}
    for name, rule in rules.items():
        arr = rule(data)
        out[name] = {
            "expr": rule.describe(),
            "hits": int(arr.sum()),
            "rate": float(arr.mean()) if arr.size else 0.0,
        }
    return out

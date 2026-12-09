"""形态信号评分卡 —— 经事件检验验证的 (形态 × 级别) 组合白名单。

**重要**: 有效性强烈依赖"形态 + 级别"的组合, 不能按形态一刀切。
本模块是 P5/P6 检验结果的固化产物, 是打分卡**唯一**的形态白名单来源。

## 检验口径 (板块层, 22,289 个颈线突破事件 —— **市值中性化**版本,
##           T+1 开盘买入, 含成本, 相对**同规模组等权**基准):

  市值中性化 = 每个交易日把全市场个股按流通市值分 10 组, 事件只跟**同组**
  等权收益比较 → 彻底消除市值因子暴露的混淆。

  流通股本从 `volume × 10000 / turnover_rate` 反推 (实测与真实值误差 <1%),
  历史市值 = 当前流通股本 × 历史收盘价。

| 方向 | 形态 | 级别 | n | ex10 | t10 | ex20 | t20 | 裁定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| bottom | triple_bottom | major | 1309 | +0.65% | +4.38 | +1.00% | +4.58 | ✅ 保留 |
| bottom | double_bottom | minor | 1985 | +0.42% | +3.04 | +0.62% | +3.52 | ✅ 保留 |
| bottom | double_bottom | major | 2101 | +0.38% | +3.07 | +0.68% | +4.57 | ✅ 保留 |
| bottom | cup_handle | minor | 674 | -0.77% | -4.17 | -0.79% | -3.16 | ❌ 显著负 |
| bottom | cup_handle | major | 3883 | -0.14% | -1.75 | -0.42% | -4.06 | ❌ 长持有显著负 |
| bottom | cup_handle | grand | 1953 | -0.03% | -0.30 | +0.13% | +0.88 | ❌ 无效 |
| bottom | triple_bottom | grand | 1939 | -0.11% | -1.20 | -0.13% | -0.99 | ❌ 无效 |
| bottom | triple_bottom | minor | 308 | -0.29% | -0.88 | -0.78% | -1.68 | ❌ 无效 |
| bottom | double_bottom | grand | 340 | +0.51% | +1.84 | +0.24% | +0.80 | ❌ 不显著 |
| top | triple_top | minor | 363 | -1.68% | -6.66 | -1.33% | -4.63 | ✅ 回避 |
| top | double_top | grand | 504 | -0.72% | -4.16 | +0.02% | +0.08 | ✅ 回避(10日) |
| top | double_top | major | 1846 | -0.33% | -3.51 | +0.07% | +0.53 | ✅ 回避(10日) |
| top | double_top | minor | 1842 | -0.35% | -3.54 | +0.14% | +1.00 | ✅ 回避(10日) |
| top | triple_top | grand | 2029 | -0.09% | -1.14 | -0.30% | -2.73 | ✅ 回避(20日) |
| top | triple_top | major | 1185 | -0.16% | -1.26 | -0.29% | -1.77 | ❌ 不显著 |
| top | inverse_head_shoulders | major | 7 | -0.12% | -0.12 | -2.51% | -2.45 | ❌ n=7 无效 |

**两个关键修正 (相对未中性化的初版评分卡)**:
1. **(双底, major) 从"弱正向"升级为"保留"** —— 未中性化时 20 日 t 仅 +1.83,
   中性化后 +4.57。原先的"弱"其实是市值暴露造成的假象。
2. **(倒头肩, major) 从回避集合移除** —— n 只有 7 条, t=-0.12, 不显著。
   样本量不足的组合不该进白名单。

**尺度自适应的价值**: 接入 ATR 尺度判据后, **minor 级双底从无效变为显著正向**
(t=+3.13), 说明此前"双底无效"的结论部分源于固定百分比阈值在不同波动率标的上失真。

用法:
  from quantlab.patterns.signal_scorecard import is_valid_signal, is_avoid_signal
  if is_valid_signal("triple_bottom", "major"): ...   # 可作为正向信号
  if is_avoid_signal("double_top", "grand"): ...      # 硬过滤
"""
from __future__ import annotations

# 有效正向信号 (底部形态): (形态, 级别) → 权重分
VALID_BUY_SIGNALS: dict[tuple[str, str], float] = {
    ("triple_bottom", "major"): 40.0,
    ("double_bottom", "minor"): 30.0,
    ("double_bottom", "major"): 15.0,
}

# 回避信号 (顶部形态): 命中即从候选池剔除
AVOID_SIGNALS: frozenset[tuple[str, str]] = frozenset({
    ("triple_top", "minor"),
    ("double_top", "grand"),
    ("double_top", "major"),
    ("double_top", "minor"),
    ("triple_top", "grand"),
})

# 已检验但无效的组合 —— 显式记录, 防止有人"顺手"把它们加回打分卡
INVALID_SIGNALS: dict[tuple[str, str], str] = {
    ("triple_bottom", "grand"): "20日超额 -0.13% (t=-0.99)",
    ("triple_bottom", "minor"): "20日超额 -0.78% (t=-1.68)",
    ("cup_handle", "major"): "20日超额 -0.42% (t=-4.06) 显著负",
    ("cup_handle", "minor"): "20日超额 -0.79% (t=-3.16) 显著负",
    ("cup_handle", "grand"): "20日超额 +0.13% (t=+0.88) 不显著",
    ("double_bottom", "grand"): "20日超额 +0.24% (t=+0.80) 不显著",
    ("triple_top", "major"): "20日超额 -0.29% (t=-1.77) 不显著",
    ("inverse_head_shoulders", "major"): "n=7, 20日 t=-0.45 不显著 (样本量不足)",
    ("inverse_head_shoulders", "grand"): "n=21, 20日 t=+1.52 不显著",
}


def is_valid_signal(pattern: str, scale: str) -> bool:
    """该 (形态, 级别) 组合是否可作为正向买入信号。"""
    return (pattern, scale) in VALID_BUY_SIGNALS


def is_avoid_signal(pattern: str, scale: str) -> bool:
    """该 (形态, 级别) 组合是否应触发回避 (硬过滤)。"""
    return (pattern, scale) in AVOID_SIGNALS


def signal_weight(pattern: str, scale: str) -> float:
    """正向信号的打卡分 (不在白名单则为 0)。"""
    return VALID_BUY_SIGNALS.get((pattern, scale), 0.0)


def describe() -> str:
    """可读的评分卡摘要 (用于文档与面板说明)。"""
    lines = ["有效正向信号:"]
    for (p, s), w in sorted(VALID_BUY_SIGNALS.items(), key=lambda x: -x[1]):
        lines.append(f"  {p:<24s} {s:<6s} +{w:.0f}分")
    lines.append("回避信号 (命中即剔除):")
    for p, s in sorted(AVOID_SIGNALS):
        lines.append(f"  {p:<24s} {s:<6s}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())

"""形态信号评分卡 —— 经事件检验验证的 (形态 × 级别) 组合白名单。

**重要**: 有效性强烈依赖"形态 + 级别"的组合, 不能按形态一刀切。
本模块是 P5/P6 检验结果的固化产物, 是打分卡**唯一**的形态白名单来源。

检验口径 (板块层, 23,487+ 突破事件, T+1 开盘买入, 含成本, 相对全市场等权基准):
  相对基准的超额收益 (ex) 与 t 值; |t| > 2 视为显著。

| 方向 | 形态 | 级别 | n | ex5 | t5 | ex10 | t10 | ex20 | t20 | 裁定 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| bottom | triple_bottom | major | 1464 | +0.58% | +5.56 | +0.95% | +6.45 | +1.18% | +5.82 | ✅ 保留 |
| bottom | cup_handle | minor | 183 | +0.68% | +2.01 | +0.80% | +1.89 | +0.56% | +1.01 | ⚠️ 样本少, 观察 |
| bottom | triple_bottom | grand | 3099 | +0.12% | +2.20 | -0.02% | -0.23 | -0.08% | -0.81 | ❌ 无效 |
| bottom | cup_handle | major | 4346 | +0.12% | +2.09 | +0.03% | +0.45 | -0.38% | -3.88 | ❌ 长持有转负 |
| bottom | double_bottom | minor | 1862 | -0.02% | -0.24 | +0.04% | +0.28 | +0.18% | +1.01 | ❌ 无效 |
| bottom | double_bottom | major | 2195 | -0.08% | -0.98 | -0.11% | -1.01 | -0.05% | -0.38 | ❌ 无效 |
| top | double_top | grand | 161 | -0.96% | -4.25 | -1.51% | -5.48 | -1.24% | -4.07 | ✅ 回避 |
| top | triple_top | grand | 3342 | -0.21% | -4.90 | -0.23% | -3.68 | -0.60% | -7.36 | ✅ 回避 |
| top | double_top | minor | 1657 | +0.07% | +0.96 | -0.27% | -2.60 | +0.03% | +0.18 | ❌ 20日无效 |
| top | triple_top | major | 1286 | +0.02% | +0.18 | +0.02% | +0.14 | -0.10% | -0.63 | ❌ 无效 |
| top | triple_top | minor | 113 | -0.39% | -0.95 | -0.19% | -0.39 | -0.44% | -0.66 | ❌ 无效 |
| top | inverse_head_shoulders | major | 373 | -0.22% | -1.76 | -0.37% | -2.34 | -0.39% | -1.68 | ⚠️ 弱回避 |
| bottom | triple_bottom | minor | 144 | -0.32% | -1.05 | -0.51% | -1.24 | -0.30% | -0.45 | ❌ 无效 |

用法:
  from scripts.patterns.signal_scorecard import is_valid_signal, is_avoid_signal
  if is_valid_signal("triple_bottom", "major"): ...   # 可作为正向信号
  if is_avoid_signal("double_top", "grand"): ...      # 硬过滤
"""
from __future__ import annotations

# 有效正向信号 (底部形态): (形态, 级别) → 权重分
VALID_BUY_SIGNALS: dict[tuple[str, str], float] = {
    ("triple_bottom", "major"): 40.0,
    ("cup_handle", "minor"): 25.0,      # 样本少, 权重低
}

# 回避信号 (顶部形态): 命中即从候选池剔除
AVOID_SIGNALS: frozenset[tuple[str, str]] = frozenset({
    ("double_top", "grand"),
    ("triple_top", "grand"),
    ("inverse_head_shoulders", "major"),   # 弱回避
})

# 已检验但无效的组合 —— 显式记录, 防止有人"顺手"把它们加回打分卡
INVALID_SIGNALS: dict[tuple[str, str], str] = {
    ("triple_bottom", "grand"): "20日超额 -0.08% (t=-0.81)",
    ("triple_bottom", "minor"): "20日超额 -0.30% (t=-0.45)",
    ("cup_handle", "major"): "20日超额 -0.38% (t=-3.88)",
    ("double_bottom", "minor"): "20日超额 +0.18% (t=+1.01) 不显著",
    ("double_bottom", "major"): "20日超额 -0.05% (t=-0.38)",
    ("double_top", "minor"): "20日超额 +0.03% (t=+0.18)",
    ("double_top", "major"): "20日超额 +0.38% (t=+0.18) 不显著",
    ("triple_top", "major"): "20日超额 -0.10% (t=-0.63)",
    ("triple_top", "minor"): "20日超额 -0.44% (t=-0.66)",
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

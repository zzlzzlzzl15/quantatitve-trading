"""形态信号评分卡 —— 经事件检验验证的 (形态 × 级别) 组合白名单。

**重要**: 有效性强烈依赖"形态 + 级别"的组合, 不能按形态一刀切。
本模块是 P5/P6 检验结果的固化产物, 是打分卡**唯一**的形态白名单来源。

检验口径 (板块层, 22,987 突破事件 —— **多级别枢轴窗口 + ATR 尺度自适应**版本,
          T+1 开盘买入, 含成本, 相对全市场等权基准):
  相对基准的超额收益 (ex) 与 t 值; |t| > 2 视为显著。

| 方向 | 形态 | 级别 | n | ex10 | t10 | ex20 | t20 | 裁定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| bottom | triple_bottom | major | 1345 | +0.59% | +4.12 | +0.81% | +3.88 | ✅ 保留 |
| bottom | double_bottom | minor | 2033 | +0.42% | +3.13 | +0.43% | +2.52 | ✅ 保留 |
| bottom | double_bottom | major | 2161 | +0.27% | +2.24 | +0.26% | +1.83 | ⚠️ 弱正向 |
| bottom | cup_handle | grand | 2021 | -0.02% | -0.19 | +0.13% | +0.89 | ❌ 无效 |
| bottom | cup_handle | major | 3998 | -0.03% | -0.38 | -0.44% | -4.30 | ❌ 长持有显著负 |
| bottom | triple_bottom | grand | 1997 | -0.06% | -0.68 | -0.19% | -1.51 | ❌ 无效 |
| bottom | triple_bottom | minor | 318 | -0.13% | -0.39 | -0.51% | -1.10 | ❌ 无效 |
| top | triple_top | minor | 372 | -1.69% | -6.75 | -1.12% | -4.02 | ✅ 回避 |
| top | double_top | grand | 524 | -1.14% | -6.50 | -0.57% | -2.88 | ✅ 回避 |
| top | double_top | major | 1903 | -0.42% | -4.61 | -0.11% | -0.88 | ✅ 回避(10日) |
| top | double_top | minor | 1915 | -0.35% | -3.61 | +0.04% | +0.31 | ✅ 回避(10日) |
| top | triple_top | grand | 2105 | -0.09% | -1.17 | -0.26% | -2.50 | ✅ 回避(20日) |
| top | triple_top | major | 1226 | -0.22% | -1.72 | -0.23% | -1.47 | ❌ 不显著 |

**尺度自适应的价值**: 接入 ATR 尺度判据后, **minor 级双底从无效变为显著正向** (t=+3.13),
说明此前"双底无效"的结论部分源于固定百分比阈值在不同波动率标的上失真。

用法:
  from scripts.patterns.signal_scorecard import is_valid_signal, is_avoid_signal
  if is_valid_signal("triple_bottom", "major"): ...   # 可作为正向信号
  if is_avoid_signal("double_top", "grand"): ...      # 硬过滤
"""
from __future__ import annotations

# 有效正向信号 (底部形态): (形态, 级别) → 权重分
VALID_BUY_SIGNALS: dict[tuple[str, str], float] = {
    ("triple_bottom", "major"): 40.0,
    ("double_bottom", "minor"): 30.0,
    ("double_bottom", "major"): 15.0,   # 弱正向
}

# 回避信号 (顶部形态): 命中即从候选池剔除
AVOID_SIGNALS: frozenset[tuple[str, str]] = frozenset({
    ("triple_top", "minor"),
    ("double_top", "grand"),
    ("double_top", "major"),
    ("double_top", "minor"),
    ("triple_top", "grand"),
    ("inverse_head_shoulders", "major"),   # 弱回避
})

# 已检验但无效的组合 —— 显式记录, 防止有人"顺手"把它们加回打分卡
INVALID_SIGNALS: dict[tuple[str, str], str] = {
    ("triple_bottom", "grand"): "20日超额 -0.19% (t=-1.51)",
    ("triple_bottom", "minor"): "20日超额 -0.51% (t=-1.10)",
    ("cup_handle", "major"): "20日超额 -0.44% (t=-4.30) 显著负",
    ("cup_handle", "grand"): "20日超额 +0.13% (t=+0.89) 不显著",
    ("cup_handle", "minor"): "20日超额 -0.80% (t=-3.33) 显著负",
    ("double_bottom", "grand"): "20日超额 -0.45% (t=-1.54)",
    ("triple_top", "major"): "20日超额 -0.23% (t=-1.47) 不显著",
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

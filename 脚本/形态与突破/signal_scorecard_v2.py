"""v2 形态信号评分卡 —— 由 validate_v2_patterns.py 自动生成, **勿手改**。

来源: reports/pattern_events/v2/sector_breakouts.parquet
      (wide 档召回 + 修正后的头肩底检测器)
口径: 突破日收盘确认 → T+1 开盘买入, 持有 10 日, 含双边成本 0.31%,
      超额相对同日全市场等权板块。

⚠️ 本文件里的 VALID_BUY_SIGNALS / AVOID_SIGNALS 是**全样本**裁定,
   含选择偏误 —— 端到端回测请用 yearly_whitelists.json (walk-forward)。
"""
from __future__ import annotations

# 有效正向信号 (底部形态): (形态, 级别) → 权重分
VALID_BUY_SIGNALS: dict[tuple[str, str], float] = {
    ("triple_bottom", "major"): 13.5,
    ("double_bottom", "major"): 5.2,
    ("double_bottom", "minor"): 5.0,
}

# 回避信号 (顶部形态): 命中即从候选池剔除
AVOID_SIGNALS: frozenset[tuple[str, str]] = frozenset({
    ("double_top", "minor"),
    ("inverse_head_shoulders", "grand"),
    ("inverse_head_shoulders", "major"),
})

# 已检验但未采用的组合 —— 显式记录, 防止被顺手加回
INVALID_SIGNALS: dict[tuple[str, str], str] = {
    ("cup_handle", "grand"): "H=10 均值超额 +0.11% (t=-0.14, 2020 条)",
    ("cup_handle", "major"): "H=10 均值超额 -0.03% (t=-0.14, 3997 条)",
    ("cup_handle", "minor"): "H=10 均值超额 -0.79% (t=-1.78, 695 条)",
    ("double_bottom", "grand"): "H=10 均值超额 +0.74% (t=+0.66, 321 条)",
    ("double_top", "grand"): "顶部 H=10 均值超额 -0.49% (t=-2.33) —— 未进回避集合",
    ("double_top", "major"): "顶部 H=10 均值超额 -0.17% (t=-1.77) —— 未进回避集合",
    ("head_shoulder_bottom", "grand"): "H=10 均值超额 +0.07% (t=+0.53, 1740 条)",
    ("head_shoulder_bottom", "major"): "H=10 均值超额 +0.27% (t=+0.28, 1254 条)",
    ("head_shoulder_bottom", "minor"): "H=10 均值超额 +1.05% (t=+2.52, 197 条)",
    ("inverse_head_shoulders", "minor"): "顶部 H=10 均值超额 -0.23% (t=-0.25) —— 未进回避集合",
    ("triple_bottom", "grand"): "H=10 均值超额 +0.04% (t=-0.03, 2000 条)",
    ("triple_bottom", "minor"): "H=10 均值超额 -0.13% (t=-0.46, 287 条)",
    ("triple_top", "grand"): "顶部 H=10 均值超额 -0.15% (t=-0.62) —— 未进回避集合",
    ("triple_top", "major"): "顶部 H=10 均值超额 +0.04% (t=-0.67) —— 未进回避集合",
    ("triple_top", "minor"): "顶部 H=10 均值超额 -1.39% (t=-3.27) —— 未进回避集合",
}


def is_valid_signal(pattern: str, scale: str) -> bool:
    """该 (形态, 级别) 组合是否可作为正向买入信号。"""
    return (pattern, scale) in VALID_BUY_SIGNALS


def is_avoid_signal(pattern: str, scale: str) -> bool:
    """该 (形态, 级别) 组合是否应触发回避 (硬过滤)。"""
    return (pattern, scale) in AVOID_SIGNALS


def signal_weight(pattern: str, scale: str) -> float:
    """正向信号的打分分 (不在白名单则为 0)。"""
    return VALID_BUY_SIGNALS.get((pattern, scale), 0.0)


def describe() -> str:
    """可读的评分卡摘要。"""
    lines = ["有效正向信号:"]
    for (p, s), w in sorted(VALID_BUY_SIGNALS.items(), key=lambda x: -x[1]):
        lines.append(f"  {p:<24s} {s:<6s} +{w:.0f}分")
    lines.append("回避信号 (命中即剔除):")
    for p, s in sorted(AVOID_SIGNALS):
        lines.append(f"  {p:<24s} {s:<6s}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())

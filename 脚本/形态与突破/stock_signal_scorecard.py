"""个股层形态信号评分卡 —— 与板块层结论**完全相反**。

⚠️ 板块层评分卡 (`signal_scorecard.py`) **不能**照搬到个股层。
两层的检验结果方向相反, 必须分开维护。

检验口径 (个股层, 226,435 个个股颈线突破事件 (市值中性化后), 5,217 只个股,
          T+1 开盘买入, 含成本 0.31%, 相对**同市值组等权**基准):

  市值中性化 = 每个交易日把全市场个股按流通市值分 10 组, 事件只跟**同组**
  等权收益比较 → 消除市值因子暴露的混淆。

| 方向 | 形态 | 级别 | n | 中位市值 | ex10 | t10 | ex20 | t20 | 裁定 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| bottom | double_bottom | minor | 27561 | 53亿 | -0.75% | **-9.56** | -0.81% | **-7.61** | ❌ 显著负 |
| bottom | cup_handle | major | 35082 | 55亿 | -0.38% | **-6.05** | -0.59% | **-7.03** | ❌ 显著负 |
| bottom | triple_bottom | grand | 17341 | 51亿 | -0.35% | -5.15 | -0.47% | -4.87 | ❌ 显著负 |
| bottom | double_bottom | major | 13720 | 54亿 | -0.70% | -6.44 | -0.62% | -4.14 | ❌ 显著负 |
| bottom | triple_bottom | minor | 9220 | 49亿 | -0.41% | -3.37 | -0.78% | -4.68 | ❌ 显著负 |
| bottom | double_bottom | grand | 1470 | 61亿 | -1.36% | -3.66 | -2.15% | -4.92 | ❌ 显著负 |
| bottom | triple_bottom | major | 19491 | 50亿 | -0.19% | -2.54 | -0.18% | -1.73 | ❌ 显著负 |
| bottom | cup_handle | grand | 13522 | 63亿 | -0.17% | -1.62 | -0.20% | -1.41 | ❌ 无信息 |
| bottom | cup_handle | minor | 11350 | 54亿 | +0.01% | +0.05 | -0.06% | -0.36 | ❌ 无信息 |
| top | double_top | major | 11773 | 46亿 | -0.59% | **-8.07** | -0.33% | -2.99 | ✅ 回避 |
| top | double_top | grand | 1223 | 39亿 | -1.76% | **-7.25** | -1.73% | -5.63 | ✅ 回避 |
| top | triple_top | major | 16444 | 49亿 | +0.01% | +0.12 | -0.13% | -1.41 | ❌ 无效 |
| top | triple_top | grand | 13681 | 50亿 | +0.15% | +2.13 | +0.12% | +1.25 | ❌ 转为正向 |
| top | double_top | minor | 26773 | 47亿 | +0.00% | +0.02 | +0.19% | +2.65 | ❌ 转为正向 |
| top | triple_top | minor | 7738 | 47亿 | -0.21% | -1.98 | -0.10% | -0.65 | ❌ 无效 |
| top | inverse_head_shoulders | major | 21 | 31亿 | +1.30% | +1.16 | +4.69% | +2.06 | ❌ n=21, 与板块层反向 |

## 四条关键结论

1. **个股层没有任何可用的底部形态买点** —— 所有底部形态突破都显著跑输市场。
   个股自身的颈线突破太嘈杂, alpha 在**板块层**, 不在个股层。
   → 第三层选股**不接入**个股形态买点信号。

2. **个股层的双顶是有效的回避信号** (major t=-8.07, grand t=-7.25):
   刚在个股上突破双顶的股票, 之后 10 日显著跑输。
   → 第三层可以把这类个股从候选池里剔掉 (唯一被验证有效的个股形态用途)。

3. **市值中性化后有三条结论翻转** —— 未中性化时 triple_top|grand / triple_top|major /
   double_top|minor 也被列为回避, 中性化后它们**转为正向或无效**。
   说明那部分负超额其实是市值暴露的伪影, 不是形态本身。

4. **倒头肩(反马鞍)方向相反**: 板块层无效 (n=7), 个股层 20 日超额 +4.69% (t=+2.06)
   —— 但 n=21, 样本太小不足以采信, 两层都不使用。

用法:
  from quantlab.patterns.stock_signal_scorecard import STOCK_AVOID_SIGNALS
  if (pattern, scale) in STOCK_AVOID_SIGNALS: ...   # 从候选池剔除
"""
from __future__ import annotations

# 个股层回避信号 (顶部形态): 命中即从候选池剔除
# ⚠️ 与板块层不同 —— 这里**没有**任何买点, 双顶|minor / 三重顶|minor|grand 均无效
STOCK_AVOID_SIGNALS: frozenset[tuple[str, str]] = frozenset({
    ("double_top", "major"),      # 10日 -0.59% (t=-8.07)
    ("double_top", "grand"),      # 10日 -1.76% (t=-7.25)
})

# 已检验但**不可用**的个股层组合 —— 显式记录, 防止有人顺手加回
STOCK_INVALID_SIGNALS: dict[tuple[str, str], str] = {
    ("double_bottom", "minor"): "20日超额 -0.81% (t=-7.61) 显著负",
    ("double_bottom", "major"): "20日超额 -0.62% (t=-4.14) 显著负",
    ("double_bottom", "grand"): "20日超额 -2.15% (t=-4.92) 显著负",
    ("cup_handle", "major"): "20日超额 -0.59% (t=-7.03) 显著负",
    ("cup_handle", "minor"): "20日超额 -0.06% (t=-0.36) 无信息",
    ("cup_handle", "grand"): "20日超额 -0.20% (t=-1.41) 无信息",
    ("triple_bottom", "grand"): "20日超额 -0.47% (t=-4.87) 显著负",
    ("triple_bottom", "major"): "20日超额 -0.18% (t=-1.73) 显著负",
    ("triple_bottom", "minor"): "20日超额 -0.78% (t=-4.68) 显著负",
    ("double_top", "minor"): "20日超额 +0.19% (t=+2.65) 中性化后转为正向",
    ("triple_top", "grand"): "20日超额 +0.12% (t=+1.25) 中性化后转为正向",
    ("triple_top", "minor"): "20日超额 -0.10% (t=-0.65) 无效",
    ("triple_top", "major"): "20日超额 -0.13% (t=-1.41) 无效",
    ("inverse_head_shoulders", "major"): "n=21, 20日超额 +4.69% (t=+2.06) 但样本太小, 与板块层反向, 不采信",
    ("inverse_head_shoulders", "grand"): "n=25, 无信息",
}

# 个股层**没有**买点 —— 显式留空并说明原因, 防止有人以为漏写了
STOCK_VALID_BUY_SIGNALS: dict[tuple[str, str], float] = {}


def is_stock_avoid_signal(pattern: str, scale: str) -> bool:
    """该 (形态, 级别) 组合是否应触发个股层回避 (硬过滤)。"""
    return (pattern, scale) in STOCK_AVOID_SIGNALS


def describe() -> str:
    lines = ["个股层回避信号 (命中即从候选池剔除):"]
    for p, s in sorted(STOCK_AVOID_SIGNALS):
        lines.append(f"  {p:<24s} {s:<6s}")
    lines.append("个股层正向买点: 无 (所有底部形态突破均显著跑赢反向, 即跑输市场)")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())

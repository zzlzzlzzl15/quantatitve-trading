# 书籍拆解 ⑦ —— 《quantstats》(81 个绩效指标 + 蒙特卡洛破产概率)

> 来源: `external/refs/quant_books/quantstats` (stats.py 有 81 个指标函数)
> **本仓 M5/M7 的指标库** —— 本仓目前只有 6 个指标, 这里有 81 个。
> 而且**有三个直接命中本仓的核心缺口**。

---

## 0. 为什么选它

| 本仓缺口 | quantstats 对应指标 |
|---|---|
| **多重检验校正 / Sharpe 可信度** (M7) | **`probabilistic_sharpe_ratio` (PSR)** |
| **尾部风险** (M5) | `value_at_risk` · `conditional_value_at_risk` (CVaR) · `tail_ratio` |
| **回撤持续期 / 恢复时间** (M5) | **`ulcer_index`** · **`upi`** (Ulcer Performance Index) |
| **破产概率** (M5) | **`risk_of_ruin`** + **蒙特卡洛 bust_probability** |
| **路径依赖评估** (M7) | `cpc_index` ( probabilistic Sharpe 的"路径"版本) |

**★ 这三个指标是本仓 18+ 个方向全部没有用过的。**

---

## 1. ★★ PSR (Probabilistic Sharpe Ratio) —— 直接命中 M7 的多重检验缺口

### 1.1 本仓的问题

本仓测了 18+ 个方向, 每个都报一个夏普。**但没做选择偏差校正。**
ML4T 第 16 章说得很清楚:

> "Assess whether a reported Sharpe ratio is credible by separating
> **fixed-strategy estimation error** from **selection bias**"

### 1.2 PSR 是什么

PSR 回答: **假设真实夏普是 0, 观测到这个夏普的概率是多少?**

标准公式:
```
PSR = Φ( (SR̂ - SR*) × √(T-1) / √(1 - γ̂₃·SR̂ + (γ̂₄-1)/4·SR̂²) )
```
其中:
- `SR̂` 观测夏普, `SR*` 基准夏普 (通常是 0)
- `T` 观测期数
- `γ̂₃` 偏度, `γ̂₄` 峰度
- `Φ` 正态累积分布

### 1.3 ★ 为什么本仓必须要它

**quantstats 的指标清单里明确有:**
```
probabilistic_ratio
probabilistic_sharpe_ratio
probabilistic_sortino_ratio
probabilistic_adjusted_sortino_ratio
```

**本仓的"七道门"里没有任何一道做这个。** 这意味着:
- S15/S29 的夏普 0.54 / 0.46, 有多少是真的?
- S38 的验证期夏普 0.67, 有多少是"18 个里挑出来的"?

**★ 这是本仓最该立刻补的一个指标。** 成本极低 (一个公式), 价值极高。

---

## 2. ★★ 蒙特卡洛破产概率 —— 直接命中"回撤 ≤10%"这个硬约束

### 2.1 用法

```python
mc = qs.stats.montecarlo(returns, sims=1000, bust=-0.20, goal=0.50)
print(f"Bust probability: {mc.bust_probability:.1%}")
print(f"Goal probability: {mc.goal_probability:.1%}")
```

**做法: 洗牌历史收益, 生成 1000 条随机路径, 统计有多少条触及破产线。**

### 2.2 ★ 为什么这对本仓特别重要

用户的约束是 **年化 ≥40%, 回撤 ≤10%**, 但这两个是**样本内统计量**。

**蒙特卡洛问的是另一个问题:**
> "如果未来只是历史收益的随机重排, 我的策略有多大概率会击穿 -10%?"

**→ 对 10~20 万本金, 这个问题的答案决定策略能不能真的持有。**

本仓当前的现状:
| 方案 | 样本内回撤 | **未来击穿 -10% 的概率** |
|---|---:|---|
| 纯期货腿 | -9.81% | **未知** ← 临界值! |
| S38 股票腿 | -14.10% | **未知** (样本内已超) |

**纯期货腿的回撤 -9.81% 恰好卡在 -10% 约束的边缘** ——
蒙特卡洛破产概率很可能不低。**这是必须知道的。**

### 2.3 输出的统计量

```python
{
    'min': -0.15,     # 最差路径的终值
    'max': 0.85,      # 最好路径
    'mean': 0.32,     # 平均
    ...
}
```

**→ "最差路径"比"最大回撤"更悲观也更有信息量。**

---

## 3. ★ Ulcer Index 与 UPI —— 路径依赖的回撤度量

### 3.1 什么是 Ulcer Index

```
UI = sqrt( Σ (回撤百分比)² / N )      # 回撤深度的均方根
```

**与最大回撤的区别**:
| | 最大回撤 | Ulcer Index |
|---|---|---|
| 考虑 | 最差那一次 | **所有**回撤期 |
| 深度 | 峰值谷底 | 相对于高点的百分比 |
| 平滑 | 单点, 噪声大 | 平方根, 相对平滑 |

### 3.2 UPI (Ulcer Performance Index)

```
UPI = (年化收益 - 无风险) / Ulcer Index
```

**→ 这就是"卡玛比率的平滑版"**, 对本仓的"年化/回撤"指标是升级。

### 3.3 ★ 对本仓的意义

本仓 S38 的回撤 -14.10% 是一个**单点数字**。
但用户真正关心的是"**持有过程有多难受**":
- 每次 -5% 跌一下就恢复, 和一次 -14% 长期不恢复, 感受完全不同
- **回撤持续期/恢复时间** (ML4T 第 19 章) 和 Ulcer Index 测的是同一件事

**→ 本仓应该同时报告: 最大回撤 + Ulcer Index + 最长回撤持续天数 + 恢复时间。**

---

## 4. ★ risk_of_ruin —— 破产风险

```python
qs.stats.risk_of_ruin(returns)
```

与蒙特卡洛相关但更直接: 权益归零的概率。

**→ 对小本金 (10~20万) + 期货杠杆, 这是必须算的。**

---

## 5. 完整的 81 个指标 (按类别)

### 收益类
`expected_return` · `geometric_mean` · `ghpr` · `cagr` · `rar` · `avg_return`

### 风险类
`volatility` · `rolling_volatility` · `implied_volatility` · `value_at_risk` ·
`var` · `conditional_value_at_risk` · `cvar` · `expected_shortfall` ·
`tail_ratio` · `skew` · `kurtosis` · `ulcer_index` · `risk_of_ruin`

### 风险调整收益类
`sharpe` · **`smart_sharpe`** · `sortino` · `smart_sortino` · `adjusted_sortino` ·
`treynor_ratio` · `omega` · `calmar` · `serenity_index` · `gain_to_pain_ratio` ·
`cpc_index`

### 概率类 (★ M7 的核心)
`probabilistic_ratio` · **`probabilistic_sharpe_ratio`** ·
`probabilistic_sortino_ratio` · `probabilistic_adjusted_sortino_ratio`

### 交易质量类 (★ 本仓完全缺失)
`exposure` · `win_rate` · `avg_win` · `avg_loss` · `payoff_ratio` ·
`win_loss_ratio` · `profit_ratio` · **`profit_factor`** · `best` · `worst` ·
`consecutive_wins` · `consecutive_losses`

### 分布/稳健性类
`compsum` · `comp` · `distribution` · `outliers` · `remove_outliers` ·
`autocorr_penalty` · `pct_rank`

### ★ 三个"聪明"变体 (本仓完全不知道)
| 指标 | 修正了什么 |
|---|---|
| **`smart_sharpe`** | 把非正收益的时段排除 (而非当作 0) |
| **`smart_sortino`** | 同上, 用于 Sortino |
| **`adjusted_sortino`** | 对下行波动做统计调整 (考虑收益序列的偏斜) |

**→ 本仓所有夏普/Sortino 都是"原始版"。**

---

## 6. 本仓可直接抄的标准做法 (按优先级)

| # | 做法 | 本仓状态 | 成本 | 价值 |
|---|---|---|---|---|
| **1** | **PSR (概率夏普)** + 最小可接受夏普 | ❌ | 极低 | **高** — 回答"18个里挑的是不是真的" |
| **2** | **蒙特卡洛破产概率** (bust=-10%) | ❌ | 低 | **高** — 纯期货腿 -9.81% 卡在约束边缘 |
| **3** | **Ulcer Index + UPI** | ❌ | 极低 | 中高 — 路径依赖的回撤 |
| **4** | **最长回撤持续期 + 恢复时间** | ❌ | 低 | 中高 |
| **5** | **交易质量指标** (胜率/盈亏比/Profit Factor/连亏) | ❌ | 低 | 中高 — M3 换手决策 |
| **6** | **skew/kurtosis** | ❌ | 极低 | 中 — CVaR 的前置 |
| **7** | **smart_sharpe / adjusted_sortino** | ❌ | 极低 | 低 |
| **8** | **risk_of_ruin** | ❌ | 极低 | 中 — 小本金 |

---

## 7. ★ 本仓当前最该做的一件事

**给所有已证伪/已通过的方案算一遍 PSR 和蒙特卡洛破产概率。**

**理由**:
1. PSR 能回答 "S15/S29/S38 的 alpha 是真的吗" —— 本仓 18 个方向从未做过
2. 蒙特卡洛能回答 "纯期货腿 (-9.81%) 在未来击穿 -10% 的概率有多大" ——
   **这是用户硬约束的直接风险**
3. 两个都是**纯后处理**, 不需要重跑回测, 成本极低

**→ 而且如果 PSR 显示 S38 的验证期夏普 0.67 其实不显著,
那说明"择时层有效"的整个叙事需要重新审视。**

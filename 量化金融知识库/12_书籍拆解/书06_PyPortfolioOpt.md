# 书籍拆解 ⑥ —— 《PyPortfolioOpt》(组合优化的五道菜)

> 来源: `external/refs/quant_books/PyPortfolioOpt` (cookbook 5 个配方, docs 27 个文件)
> **本仓 M3/M11 的标准做法实例化** —— ML4T 第 17 章讲的每一项, 这里都有可运行的代码。

---

## 0. 为什么选它

ML4T 第 17 章说"组合构建要形式化为 期望收益+协方差+约束+杠杆+再平衡",
但没给代码。**PyPortfolioOpt 的 cookbook 就是这一章的实操版**。

而且它直接命中本仓 M3/M11 的三个缺口:
- **逆波动率 / 分层风险平价 (HRP)** —— 本仓只做了等权
- **半方差 / CVaR 优化** —— 对应本仓 M5 的尾部风险缺口
- **交易成本目标函数** —— 对应本仓 M6 的成本缺口

---

## 1. 配方 1: 风险与收益模型 —— 怎么估才靠谱

### 1.1 ★ 协方差矩阵的四种估计法

| 方法 | 说明 | 本仓 |
|---|---|---|
| **Sample covariance** | 简单样本协方差 (不稳定) | — |
| **Ledoit-Wolf shrinkage** | 收缩估计 (协方差矩阵的黄金标准) | ❌ |
| **Exponential covariance** | 指数加权 (近期权重高) | ❌ |
| **BlackRock Risk Model** | 因子协方差 | ❌ |

**→ 本仓在算任何涉及协方差的东西时都是简单样本协方差。**
Ledoit-Wolf 收缩是最低成本的改进。

### 1.2 ★ 收益估计的关键警告

> "it is often a **bad idea** to provide returns using a simple estimate like the mean of past returns.
> Unless you have a proprietary method for estimating returns, research suggests you may be
> **better off not providing expected returns** – you can then just find the `min_volatility()`
> portfolio or use `HRP`."

**→ 这是对 M3 的直接指导: 本仓不该去猜预期收益, 而应该做最小方差或 HRP。**

### 1.3 基准: 组合优化不需要全宇宙

> "Some people just provide the whole universe of stocks, but I don't think this is a good idea"

**→ 本仓选股是 5870 只取 20 只, 已经是筛选后的。但组合优化层不同。**

---

## 2. 配方 2: 均值-方差优化 (MVO) 的 7 个变体

### 2.1 ★ Long/Short 最小方差

> "There is a good deal of research that demonstrates that these
> **global-minimum variance (GMV) portfolios outperform mean-variance optimized portfolios**."

**→ 等权是最强的基准之一。** 本仓 M3 用等权是对的。

### 2.2 Max Sharpe + 行业约束

需要三样东西:
1. `sector_mapper` (行业映射)
2. 行业上下限
3. 收益估计

**→ 本仓 M3 的"行业中性化"缺口, 这里给了完整实现路径。**

### 2.3 ★ 给定风险上限, 最大化收益 (L2 正则)

> "we've decided that we can't accept anything more than 15% volatility"

**→ 本仓的硬约束"回撤 ≤10%"可以类比成"波动 ≤X%"的约束优化。**

### 2.4 给定收益下限, 最小化风险 + 市场中性

### 2.5 ★★ 半方差 (Semi-variance) 优化

> "we'll minimise the portfolio **semivariance (i.e downside volatility)** subject to a return constraint"

**★ 这是本仓 M5 最该抄的一个!** 用户的核心诉求是"压回撤",
而**半方差 = 只惩罚下行波动**, 比标准差更贴切。

PyPortfolioOpt 提供 `EfficientSemivariance`, 也支持 Ledoit-Wolf 收缩版。

### 2.6 ★★ CVaR 优化

> "we will find the portfolio that maximises return subject to a **CVaR constraint**"
> "Before doing this, let's first compute the **95%-CVaR** for the max-sharpe portfolio"

**→ 这正是本仓 M5 的缺口 (VaR/CVaR)。而且 PyPortfolioOpt 直接支持 CVaR 目标。**

### 2.7 高效前沿绘图

- 无约束: critical line algorithm
- 有约束: 采样 10,000 个组合 (Dirichlet 分布采样权重) 画散点

---

## 3. 配方 3: 高级 MVO —— 自定义目标函数

### 3.1 ★★ 交易成本目标函数

> "Let's say that you already have a portfolio, and want to now optimize it.
> It could be **quite expensive to completely reallocate**, so you may want to take into account
> transaction costs."

**→ 本仓 M3 每月全换 Top20, 从没在优化里考虑过换手成本。这是 M3/M6 的交叉缺口。**

### 3.2 内置目标函数清单

| 目标 | 说明 |
|---|---|
| Portfolio variance | 波动率平方 |
| Portfolio return | 收益 |
| Sharpe ratio | 夏普 |
| **L2 regularisation** | 减少非零权重 (稀疏化) |
| Quadratic utility | 二次效用 |
| **Transaction cost model** | 简单交易成本模型 |

### 3.3 凸 vs 非凸

- **凸目标** → 有理论保证, 求解可靠
- **非凸目标** → "Optimization in general is a very hard problem"

**→ 本仓若做组合优化, 应坚持凸目标 (如带 L2 正则的最小方差)。**

---

## 4. 配方 4: Black-Litterman —— 把"观点"变成配置

### 4.1 核心思想

> "converting your **views on asset returns**, along with your **uncertainty in these views**,
> into a portfolio"

**→ 这正是本仓 M4 择时层想做的事, 但形式化得更好:
择时信号 = 一个"观点", 配上"置信度"。**

### 4.2 三个要素

| 要素 | 含义 | 本仓对应 |
|---|---|---|
| **P (picking matrix)** | 观点映射到哪些资产 | 择时信号 → 哪些 ETF |
| **Q (view vector)** | 每个观点的幅度 | 仓位 0%/100% |
| **Ω (uncertainty)** | 观点的不确定性 | ★ 本仓完全没有 |

### 4.3 ★ Idzorek 方法 —— 置信度 → Ω

> "Idzorek's method. It allows you to specify a vector/list of **percentage confidences**."

**★ 这是本仓 S34-S42 反复缺失的东西**: 所有择时信号都是硬 0/1，
**没有表达"我有多确信"**。

**→ 例如**: ML 信号在训练期表现好时可以给 60% 置信度 (仓位 0.4),
在验证期衰减时可以给 20% (仓位 0.8)。这比固定 0/1 更有信息量。

**→ 而本仓 S40 证明 "0/1 才有效" —— 但那是因为没有置信度机制,
硬切只会两头不彻底。BL 的连续权重可能正是解法。**

---

## 5. 配方 5: 分层风险平价 (HRP)

### 5.1 核心思想

> "HRP is a modern portfolio optimization method **inspired by machine learning**.
> The idea is that by examining the **hierarchical structure** of the market, we can better diversify."

### 5.2 与 MVO 的关键区别

> "HRP uses a completely different backend, so it is currently not possible to pass
> **constraints** or specify an objective function."

**→ HRP 不需要预期收益估计** —— 只需要历史收益。
这正好解决配方 1 里"预期收益难估"的问题。

### 5.3 流程

```
1. 用收益相关矩阵做层次聚类 → 树状图 (dendrogram)
2. 按聚类树递归分配权重 (准对角化 + 递归二分)
3. 得到最小方差的近似解
```

**→ 本仓 M11 的三腿组合 (股票/期货/ETF) 正好可以用 HRP 分配权重,
而且不需要猜哪条腿的预期收益更高。**

### 5.4 树状图的行业含义

> "you can see that most of the clusters make a lot of sense. For example,
> AMD and NVDA (both semiconductor manufacturers) are grouped."

---

## 6. 本仓可直接抄的标准做法

| # | 做法 | 所在配方 | 本仓状态 | 优先级 |
|---|---|---|---|---|
| 1 | **Ledoit-Wolf 收缩协方差** | 1 | ❌ | **高** |
| 2 | **不做预期收益估计**, 用 min_vol 或 HRP | 1 | ❌ (本仓也没估, 是好事) | — |
| 3 | **半方差优化** (只罚下行) | 2 | ❌ | **高** (贴"压回撤"目标) |
| 4 | **CVaR 约束优化** | 2 | ❌ | **高** (M5 缺口) |
| 5 | **交易成本目标函数** | 3 | ❌ | **高** (M3×M6 交叉) |
| 6 | **L2 正则** (稀疏化权重) | 3 | ❌ | 中 |
| 7 | **Idzorek 置信度 → Ω** | 4 | ❌ | **高** (择时层的连续化) |
| 8 | **HRP 分配多腿权重** | 5 | ❌ | **高** (M11) |
| 9 | 行业约束 + sector_mapper | 2 | ❌ | 中 |
| 10 | 高效前沿 + Dirichlet 采样绘图 | 2 | ❌ | 低 |

---

## 7. ★ 三条对本仓最有启发的

### 7.1 "不估预期收益" 也是一种策略

本仓 M3 的选股是"因子排序取前20", 本质上回避了预期收益估计 —— **这是对的**。
但 M11 的三腿分配 (股票10%/期货70%/ETF20%) 是**手拍的**, 缺了依据。

**→ 用 HRP 重新分配三腿权重, 是有理论依据的做法。**

### 7.2 半方差比标准差更贴切

用户的目标是"压回撤", 标准差把上涨的波动也罚了。
**半方差只罚下行** —— 直接对应诉求。

### 7.3 ★ 置信度机制可能解决 S40 的困境

S40 的结论: ML 的 0/1 仓位有效, 连续仓位无效 (两头不彻底)。
**但那是因为没有置信度。** Black-Litterman 的 Ω 提供了一个
"根据信号强弱连续调整"的框架, 而且有理论支撑。

**→ 这值得测: 用 ML 预测值的强度构造置信度, 而不是硬切 -1.0σ。**

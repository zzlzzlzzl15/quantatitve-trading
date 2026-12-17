# 书籍拆解 ① —— 《Machine Learning for Trading》(ML4T)

> 来源: `external/refs/quant_books/machine-learning-for-trading` (GitHub, 27 章, 559 个文档文件)
> 这是本仓**最重要的参考书** —— 它是唯一一本**章节结构与量化金融模块几乎一一对应**的书。

---

## 0. 为什么选它

27 章的目录本身就是一份**量化金融模块地图**:

| 章 | 标题 | 对应本仓模块 |
|---|---|---|
| 1 | The Process Is Your Edge | **M10 研究方法** |
| 2 | The Financial Data Universe | **M0/M1 数据层** |
| 3 | Market Microstructure | **M6 执行与成本** |
| 4 | Fundamental and Alternative Data | M2 信号因子 |
| 5 | Synthetic Financial Data | M10 研究方法 |
| 6 | Strategy Research Framework | **M10 研究方法** |
| 7 | Defining the Learning Task | M2 信号因子 (标签设计) |
| 8 | Financial Feature Engineering | M2 信号因子 |
| 9 | Model-Based Feature Extraction | M2 信号因子 |
| 10 | Text Feature Engineering | M2 信号因子 |
| 11 | The ML Pipeline | M10 研究方法 |
| 12 | Gradient Boosting | M2 (本仓 S34/S39 用的就是 GBDT) |
| 13 | Deep Learning for Time Series | M2 |
| 14 | Latent Factor Models | **M8 归因** |
| 15 | Causal Machine Learning | **M10 研究方法** |
| 16 | Strategy Simulation | **M7 评估与验证** |
| 17 | Portfolio Construction | **M3 组合构建** |
| 18 | **Transaction Costs** | **M6 执行与成本** ⚠️ 本仓缺口 |
| 19 | **Risk Management** | **M5 风险管理** ⚠️ 本仓缺口 |
| 20 | Strategy Synthesis | M11 组合架构 |
| 21 | RL for Execution and Hedging | M6 |
| 22 | RAG for Financial Research | M10 |
| 23 | Knowledge Graphs | M10 |
| 24 | Autonomous Agents | M10 |
| 25 | Live Trading Systems | **M9 实盘与监控** |
| 26 | MLOps and Governance | M9 |
| 27 | The Systematic Edge | 总纲 |

---

## 1. 第 1 章 The Process Is Your Edge —— 最该先读的一章

**核心论点**: 在交易里, 持久业绩**更少取决于模型有多花哨, 而更取决于能否维持一套能在市场变化、信号噪音、现实摩擦下存活的研究流程**。

### 1.4 节的论断直接命中本仓

> "regime concepts can support explanation, robustness checks, and live monitoring,
> while insisting that regimes are primarily a **risk lens rather than a reliable timing signal**."

**→ 这正是本仓 S35 (周期择时) 和 S41/S42 的结论。** 书的作者早就说了:
**周期是风险视角, 不是择时信号。** 本仓花了几十个实验才走到这一步。

### 第 1 章给的概念区分 (本仓缺的)

| 概念 | 含义 | 本仓 |
|---|---|---|
| Structural breaks | 结构突变 (制度变化) | ❌ 未系统处理 |
| **Regimes** | 市场状态 (可识别但非平稳) | ✅ S35 做了 |
| **Data drift** | 数据分布变化 | ⚠️ S38 的"逐年持股率剧烈波动"就是 |
| **Concept drift** | 概念/关系变化 | ⚠️ S34 的"ML逐年衰减"就是 |
| Online detection | 在线检测 | ❌ 未做 |

### 1.2 节的 ML4T 工作流骨架

```
① 时点正确的数据基础设施 (point-in-time correct)
② 明确的范围规则 (scoping rules / invariants)
③ 迭代的特征与模型开发
④ 真实的策略设计 (realistic strategy design)
⑤ 部署纪律
⑥ 持续监控 + 反馈回路回到研究
```

**本仓对照**:
| 环节 | 本仓状态 |
|---|---|
| ① 时点正确数据 | ✅ 修过 (S37 训练集留 gap) |
| ② 范围规则 | ⚠️ 事后定阈值是隐患 (M10 已记录) |
| ③ 特征与模型 | ✅ S39 的 20 维特征 |
| ④ 真实策略设计 | ✅ 涨跌停、T+1、成交约束都做了 |
| ⑤ 部署纪律 | ⚠️ 状态 (仅 ST 预警) |
| ⑥ 监控反馈 | ❌ 未做 |

### 1.2 节的"证据边界"

> **探索 (exploration) 与确认 (confirmation) 之间的证据边界**:
> 试验日志 (trial logging)、封存留出集 (sealed holdouts)、选择感知评估 (selection-aware evaluation)

**→ 这直接对应本仓 M7 的"多重检验"缺口。** 本仓测了 18+ 方向, 必然有假阳性,
但没有做 deflated Sharpe 或 PBO。

---

## 2. 第 18 章 Transaction Costs —— 本仓最该补的

**核心论点**:
> "many strategies fail not because the forecast is wrong, but because the **implementation problem was ignored**."

### 2.1 成本进入流程的哪些环节

不只是回测里的一个扣减项, 而是影响**因子评估 → 模拟 → 组合构建 → 风险管理 → 生产监控**全流程的**约束**。

### 2.2 成本分类 (本仓目前只有一个"固定手续费")

| 类别 | 内容 | 本仓 |
|---|---|---|
| **Explicit** | 显性成本: 佣金、印花税、过户费、交易所费 | ✅ 股票 0.13% / ETF 0.06% |
| **Implicit** | 隐性成本: **买卖价差 (spread)**、冲击成本 (impact) | ❌ **完全缺失** |
| **Capacity** | 容量相关: 策略规模上限 | ❌ 未做 |

### 2.3 成本随市场状态变化 ★

> "cost parameters are not stationary and must be conditioned on
> **time of day, volatility, liquidity, and stress**"

**→ 本仓的固定费率假设在 2015 / 2024-09-30 这种高波动期会严重低估成本。**
S42 的短周期候选信号尤其敏感。

### 2.4 基线成本模型 (本仓可直接抄)

| 模型 | 形式 | 适用 |
|---|---|---|
| Spread-based | 成本 ∝ 半价差 | 最小实现 |
| **Linear impact** | 成本 ∝ 成交量占比 | 中等 |
| **Square-root Impact** | 成本 ∝ √(订单量/日均量) | 行业标准 |

### 2.5 执行算法对比

| 算法 | 冲击 | 时机风险 | 信号衰减 |
|---|---|---|---|
| TWAP | 低 | 高 | 高 |
| VWAP | 低 | 中 | 中 |
| Adaptive participation | 中 | 低 | 低 |
| **Almgren-Chriss 优化执行** | 最优 | 可控 | — |

### 2.7 ★ 经济可行性判据 (本仓完全没做)

| 指标 | 含义 |
|---|---|
| **Break-even turnover** | 换手率高到多少就无利可图 |
| **Minimum required edge** | 最小所需超额 |
| **Alpha-to-go** | 还能消耗多少 alpha |
| **Capacity analysis** | 容量上限 |
| **Precommitted kill criteria** | 预先承诺的止损线 |

**→ 本仓的 S42 结论"短周期信号高频来自噪音"可以用 break-even turnover 量化。**

---

## 3. 第 19 章 Risk Management —— 目标回撤 ≤10% 的工具箱

### 3.1 风险管理是**系统设计**的一部分, 不是事后报告

> "a strategy is **not deployable** until its limits, escalation rules, and governance
> artifacts are defined **in advance**, auditable, and point-in-time safe."

**→ 本仓 M9 缺"预先定义的止损/升级规则"。**

### 3.2 实用风险分类

| 风险 | 可观测代理 | 本仓 |
|---|---|---|
| Market | beta | ✅ 已分解 |
| **Factor** | 风格因子暴露 | ❌ **未做 (M8 缺口)** |
| Leverage | 保证金占用 | ✅ 期货小仓位 |
| Concentration | 单标的/单行业 | ⚠️ 20只等权但无行业约束 |
| **Liquidity** | 冲击成本 | ❌ 未做 |
| Model | 模型失效 | ⚠️ 无漂移监控 |
| Operational | 操作风险 | ⚠️ 仅 ST 预警 |

### 3.3 尾部风险: VaR 与 CVaR ★

- VaR: 分位数 (如 95% 的亏损分位)
- **CVaR: 超过 VaR 后的条件均值** —— 更能反映极端损失
- **Regime-conditional**: 分市场状态估 (本仓 S35 的周期分类正好可用于这个!)
- **Liquidity-aware**: 流动性调整后的尾部估计

**→ 本仓的 M5 只看最大回撤, 没有 CVaR。而"回撤 ≤10%"这个硬约束
用 CVaR 表达会更准确。**

### 3.4 路径风险 (Path Risk) ★ 本仓完全没测

| 指标 | 含义 | 本仓 |
|---|---|---|
| Drawdown depth | 回撤深度 | ✅ 有 |
| **Drawdown duration** | **回撤持续多久** | ❌ **未做** |
| **Recovery time** | **恢复所需时间** | ❌ **未做** |
| Time-to-recovery | 同上 | ❌ 未做 |

**→ 对 10~20 万本金的个人投资者, "回撤 -12% 但要 18 个月才回本"和
"-9% 但 3 个月回本"是完全不同的体验。本仓只看了深度。**

### 3.5 压力测试 ★ 缺口

- **Historical**: 历史危机重放 (2008/2015/2018/2022)
- **Hypothetical**: 假设情景
- **Monte Carlo**: 蒙特卡洛
- **Reverse**: 反向压力测试 (找出能杀死策略的情景)

### 3.6 自适应风控 + kill switch

- Volatility targeting (波动率目标) ✅ 本仓期货腿已做
- Exposure caps (敞口上限) ❌
- Position-level exits (单标止损) ❌
- **Kill switches / drift monitoring** ❌

---

## 4. 第 7 章 Defining the Learning Task —— 标签设计的标准做法

本仓 S39 的失败 (学到 beta 溢价) 正是这一章要防的。

**核心**: 定义学习任务 = 定义 (预测目标, 时间范围, 标签构造, 评估方式), 这比选模型重要得多。

**本仓对应**:
| 书中要素 | 本仓做法 | 问题 |
|---|---|---|
| 预测目标 | 未来 N 日**相对全市场**超额 | ⚠️ 未做风险调整 → 学到 beta |
| 时间范围 | 10/20/60 日 | ✅ 试过三档 |
| 标签构造 | 未来收益 − 过去收益 (去趋势) | ⚠️ 择时层用了, 选股层没用 |
| 评估方式 | IC + 回测 | ✅ |

---

## 5. 第 16 章 Strategy Simulation —— 回测协议

**核心论点**: 把回测形式化为**显式的交易协议** (signal timing, execution, ...), 而不是"跑一个策略函数"。

### 5.1 回测协议必须显式声明

| 要素 | 本仓 |
|---|---|
| Signal timing | ✅ T+1 |
| Execution | ✅ T+1 开盘 |
| 涨跌停处理 | ✅ 已实现 |
| 手续费 | ✅ |
| **冲击成本** | ❌ 缺 |
| **Vectorized vs Event-driven** | ✅ 向量化 |

### 5.2 非 ML 基线 ★

> "Build and interpret a **transparent non-ML baseline strategy** that provides a stable reference point"

**→ 本仓做对了!** S29 (静态低波+动量) 就是这个基线, 而且 S39 的 ML 选股
(年化 -2.00%) 正是**跑输这个基线** (+6.56%)。

### 5.3 Sharpe 可信度 ★★

> "Assess whether a reported Sharpe ratio is credible by separating
> **fixed-strategy estimation error** from **selection bias**"

**→ 这就是本仓 M7 的"多重检验"缺口。** 本仓测了 18+ 方向,
每个都报一个夏普, 但没有做 deflated Sharpe (把选择偏差从真实夏普里剔掉)。

### 5.4 预测质量 ≠ 交易质量 ★★

> "Explain why **prediction quality and trading quality can diverge**"

**→ 本仓 S34 的核心发现正是这个**: ML 择时 IC +0.82 (预测质量极高)
但夏普 0.34 (交易质量极差)。**书里明确警告了这一点, 本仓是实证发现的。**

---

## 6. 第 17 章 Portfolio Construction —— 组合构建

| 书中要素 | 内容 | 本仓 |
|---|---|---|
| 形式化 | 期望收益 + 协方差 + 约束 + 杠杆 + 再平衡 | ⚠️ 只做了等权 |
| **简单基线** | 等权、**逆波动率**、启发式 | ✅ 等权; ❌ 逆波动率未测 |
| MVO | 均值-方差 + 收缩 + 约束 + **换手正则** | ❌ 未做 |
| **Kelly sizing** | 分数 Kelly (对数增长原则) | ❌ 未做 |
| **分层配置** | 优先分散稳定性而非直接求协方差逆 | ❌ 未做 |
| 分配器选择偏差 | 限制选分配器的过拟合 | ⚠️ 同 M7 缺口 |

**→ 本仓 M3 的缺口: 只做了等权, 没做逆波动率/分数 Kelly/分层。**

---

## 7. 第 14 章 Latent Factor Models —— 归因

PCA / 统计因子模型 / 深度因子模型, 用于**把组合收益拆成可解释的成分**。

**→ 本仓 M8 只做了 alpha/beta 两项分解, 没有做多因子归因。**

---

## 8. 第 15 章 Causal Machine Learning —— 因果

| 工具 | 本仓 |
|---|---|
| DAG + 可接受调整集 | ❌ |
| Placebo tests | ❌ |
| 敏感性分析 | ❌ |
| Double ML | ❌ |
| Bayesian STS | ❌ |
| 因果发现 (PCMCI/NOTEARS/VAR-LiNGAM) | ❌ |

**核心警告**:
> "Distinguish **predictive signal from causal effect**"

**→ 本仓 S39 的 ML 学到 beta 溢价, 就是"预测信号 ≠ 因果效果"的典型例子。**

---

## 9. 本书的"标准做法"清单 (可直接抄进本仓)

| # | 做法 | 本仓状态 | 优先级 |
|---|---|---|---|
| 1 | **交易成本分类建模** (显性/隐性/容量) | ❌ 只有固定费率 | **高** |
| 2 | **Break-even turnover / 最小所需超额** | ❌ | **高** |
| 3 | **VaR / CVaR** (含 regime-conditional) | ❌ | **高** |
| 4 | **回撤持续期 / 恢复时间** | ❌ | **高** |
| 5 | **压力测试** (历史/假设/蒙特卡洛/反向) | ❌ | 中 |
| 6 | **Sharpe 可信度检验** (剔除选择偏差) | ❌ | **高** |
| 7 | 逆波动率 / 分数 Kelly 配置 | ❌ | 中 |
| 8 | 因子暴露归因 (多因子回归) | ❌ | 中 |
| 9 | Kill switch / 漂移监控 | ❌ | 中 |
| 10 | 因果工具 (placebo/敏感性) | ❌ | 低 |
| 11 | Data drift / concept drift 的在线检测 | ❌ | 中 |

# 书籍拆解 ⑩ —— 《gs-quant》(高盛机构级量化框架)

> 来源: `external/refs/quant_books/gs-quant` (796 个文档文件, 26 个子模块)
> **本仓 M5 (风险管理) 与 M8 (归因) 的工业标准参考** —— 也是"机构量化怎么做"的最佳样本。

---

## 0. 为什么选它

本仓 25 个仓库里, gs-quant 是**最接近机构实盘标准**的:
- 高盛 (Goldman Sachs) 开源的内部级框架
- 26 个子模块, 覆盖风险/归因/情景/优化/执行/回测

**它对本仓最大的价值: 展示"风险与归因"这两个本仓最空的模块 (M5/M8)
在机构里是怎么做的。**

---

## 1. 26 个子模块地图

```
analytics      业绩分析 (datagrid 框架)          → M7
backtests      回测引擎 (6个引擎 + 执行引擎)        → M7
risk           ★ 风险 (情景/度量/变换/结果)         → M5
markets        ★ 市场 (因子分析/优化器/组合/对冲/筛选) → M8/M3/M11
models         模型 (定价)                        → M2
target         目标与风险预算                     → M11
quote_reports  报价报告                          → M7
entities       实体 (证券/指数/因子)               → M0/M1
instrument     工具定义                          → M0
interfaces     接口 (数据/执行/报价)                → M6/M9
workflow       工作流                            → M10
skills         技能定义                          → M10
```

---

## 2. ★★ M5 风险管理: 压力测试情景的设计

### 2.1 两个情景类

```python
class MarketDataShockBasedScenario:
    """基于市场数据冲击的情景"""
    def __init__(self, shocks: Mapping[MarketDataPattern, MarketDataShock], name=None)

class MarketDataVolShockScenario:
    """基于波动率冲击的情景"""
    @classmethod
    def from_dataframe(cls, asset_ric, df, ref_spot=None, name=None)
```

**→ 本仓 M5 的压力测试是空白。这两个类给了标准抽象:**
- **情景 = (模式 pattern, 冲击 shock) 的映射**
- 支持从历史数据构造 (from_dataframe)

### 2.2 ★ 风险结果的组织方式 (`risk/core.py`)

```python
class ResultInfo:      # 单个风险量的元信息
    - raw_value        # 原始值
    - risk_key         # 风险标识
    - unit             # 单位
    - error            # 错误信息
    - request_id       # 请求ID
    - composition_info # ★ 组合信息

class ErrorValue       # 错误也能作为值返回 (不中断计算)
class UnsupportedValue
```

**★ "组合信息 (composition_info)" 是本仓完全没有的概念:**
风险不是单一数字, 而是**知道它由什么组成的**。

**→ 对本仓的意义**: 报告"回撤 -14.10%"时, 能同时说清
"这个回撤主要来自哪个月/哪个周期状态/哪个持仓"。

---

## 3. ★★ M8 归因: 因子分析的标准工具 (`markets/factor_analytics.py`)

### 3.1 核心函数

```python
get_factor_analysis()              # 因子分析主函数
extract_style_factors()            # ★ 提取风格因子暴露
convert_hedge_factor_exposures()   # 对冲后的因子暴露
```

### 3.2 ★ 可视化产出

| 函数 | 产出 |
|---|---|
| `create_exposure_bar_chart()` | 因子暴露条形图 |
| **`create_style_factor_chart()`** | **风格因子图** (规模/价值/动量/低波) |
| `create_exposure_summary_table()` | 暴露汇总表 |
| `create_performance_chart()` | 绩效图 |
| `create_dynamic_performance_chart()` | 动态绩效 |
| **`create_factor_heatmap_comparison()`** | **因子热力图对比** |

### 3.3 ★ 对本仓的直接价值

**本仓的 S29 股票腿用的是 "低波 + 动量" 两个因子, 但从来没有量化过:
- 这个组合实际暴露在哪些风格因子上?
- 它的"低波"是真的低波, 还是被其他因子污染?
- 和纯等权全市场比, 它到底多了什么暴露?

**→ 用 gs-quant 的 `extract_style_factor_exposures()` 或等价的简单实现
(用本仓已有的因子面板), 就能回答这个问题。**

**这可能解释 S39 的失败**: ML 选股选出 beta 0.993 的组合,
如果做了因子归因, 可能会更早发现"它只是暴露在高 beta 上"。

---

## 4. M3/M11 组合优化与对冲 (`markets/`)

| 模块 | 内容 | 对应本仓 |
|---|---|---|
| `optimizer.py` | 组合优化器 (目标函数 + 约束 + 目标权重) | M3 |
| `hedge.py` | 对冲 | M5 |
| `portfolio_manager.py` | 组合管理 (多策略 → 资产权重) | **M11** |
| `portfolio.py` | 组合对象 | M11 |
| `position_set.py` | 持仓集合 | M3 |
| `screens.py` | 选股筛选 | M2/M3 |
| `factor.py` | 因子定义 | M2 |
| `baskets.py` | 篮子 | M3 |
| `realtime.py` | 实时 | M9 |

**★ `portfolio_manager.py` 正是本仓 M11 缺的"策略→资产权重映射层"。**
本仓三腿组合是硬编码比例, 这里有完整抽象。

---

## 5. M7 回测引擎 (`backtests/`)

### 5.1 多个引擎

| 引擎 | 用途 |
|---|---|
| `backtest_engine.py` | 通用回测引擎 |
| `generic_engine.py` | 泛型引擎 |
| `generic_engine_action_impls.py` | 动作实现 |
| **`execution_engine.py`** | **执行引擎** (M6) |
| **`equity_vol_engine.py`** | **股票/波动率引擎** (期货腿相关) |
| `predefined_asset_engine.py` | 预定义资产引擎 |
| `strategy_systematic.py` | 系统化策略 |
| `triggers.py` | 触发器 |
| `data_handler.py` / `data_sources.py` | 数据 |

### 5.2 ★ 触发器与动作分离 (`triggers.py` + `actions.py`)

```
Trigger (信号: 什么时候做)  →  Action (动作: 做什么)
```
**→ 本仓 M3 的"成交时点"目前是硬编码在回测函数里的 (`exec_lag=1`)。
机构做法是把"触发条件"和"执行动作"分开, 这样才能做事件驱动实盘。**

### 5.3 权益引擎的产出

```python
class BacktestResult:
    def get_measure_series()      # 指标序列
    def get_portfolio_history()   # 组合历史
    def get_trade_history()       # ★ 交易历史
```

**→ 本仓 M7 缺交易历史 (书04/05/09 都强调)。**

---

## 6. M6 接口层 (`interfaces/`)

`interfaces` 定义了数据、执行、报价的**标准接口**。

**→ 对本仓的意义: 如果将来做实盘, 需要"数据接口"抽象,
让回测和实盘用同一套接口但不同实现。**
这是书02 (pysystemtrade) 和书05 (nautilus) 反复强调的"语义一致"。

---

## 7. 本仓可直接抄的标准做法

| # | 做法 | 来源 | 本仓状态 | 优先级 |
|---|---|---|---|---|
| 1 | **因子暴露分析 + 风格因子图** | gs-quant | ❌ | **高** |
| 2 | **压力测试情景抽象** (pattern→shock 映射) | gs-quant | ❌ | 中 |
| 3 | **组合管理的策略→权重层** | gs-quant | ❌ 硬编码 | **高** (M11) |
| 4 | **触发器/动作分离** | gs-quant | ❌ | 中 (实盘时) |
| 5 | **风险结果的组成信息** (不只是数字) | gs-quant | ❌ | 中 |
| 6 | **交易历史** | gs-quant/书04/05 | ❌ | 中 |
| 7 | **数据/执行/报价接口抽象** | gs-quant | ❌ | 低 |

---

## 8. ★ 读 gs-quant 的方法论收获

### 8.1 机构框架的共同特征

对比本仓与 gs-quant 的模块, 有一个系统性差异:

| 维度 | 本仓 | gs-quant |
|---|---|---|
| 关注点 | **找能赚钱的信号** | **量化风险并给出可审计的解释** |
| 报告 | 年化/夏普/回撤 | 风险构成 + 因子暴露 + 情景结果 |
| 失败处理 | 记录证伪 | 每笔风险可追溯到计算过程 |

**→ 本仓的短板在第二行: 我们知道"赚了多少", 但不知道"为什么赚、风险在哪"。**

### 8.2 具体建议: **给本仓的每个策略加一张"因子暴露表"**

成本低 (用已有因子面板), 价值高:
- 立刻能看出 S29 是不是真的"低波"
- 能提前发现 S39 式的"beta 溢价"
- 能为 M11 的多腿配置提供依据 (哪条腿是同质的)

**→ 这应该是下一个要做的分析, 而不是继续找新因子。**

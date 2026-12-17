# 书籍拆解 ② —— 《pysystemtrade》(系统化交易生产框架)

> 来源: `external/refs/quant_books/pysystemtrade` (Robert Carver, 期货趋势跟踪的教科书级实现)
> **本仓最相关的一本** —— 它的核心思路正是本仓期货腿的做法 (趋势跟踪 + 波动率目标 + 多品种分散)。

---

## 0. 为什么选它

本仓期货腿 (37.43% / -9.81% / 比 4.13, 已达标) 的方法论就是这套:
**趋势跟踪 + 波动率目标 + 多品种分散 + 换手阈值**。
Carver 的书是这套方法最系统的表述。

---

## 1. 核心方法论: 从"简单交易规则"开始

作者的核心信念:
> "As systematic traders we believe that the **future will be at least a bit like the past**."

### 1.1 一个极简交易规则 (全部代码可读)

`examples/introduction/asimpletradingrule.py` —— 核心只有三行逻辑:
```
1. 算过去 N 日的均线 (或 EWMA)
2. 价格 > 均线 → 做多; 价格 < 均线 → 做空
3. 按波动率倒数定仓位 (风险平价)
```

**→ 本仓期货腿就是这个结构**: 均线/动量信号 + 目标波动 12%。

### 1.2 ★ 三个核心参数 (Carver 的最小完整策略)

| 参数 | 含义 | 本仓期货腿 |
|---|---|---|
| **入场规则** | 趋势信号 (均线/动量) | ✅ 有 |
| **持仓多久** | 持仓期限 (weeks) | ⚠️ 未显式建模 |
| **仓位大小** | 波动率倒数 (风险平价) | ✅ 目标波动 12% |
| **成本假设** | 手续费 + 滑点 | ✅ 固定费率 |

**Carver 的关键洞察**:
> **策略表现 ≈ 趋势信号的强度 × 波动率目标的利用效率 × 成本控制**

**→ 本仓期货腿年化 37.43% 就是这个乘积的结果。**

### 1.3 ★ "资金曲线形状" (Funding Curve Shape)

Carver 用**资金曲线**而非单期收益评价策略, 因为交易者关心的是:
- 每天的收益波动 (资金曲线有多"毛躁")
- 最大回撤
- 收益是否集中在少数交易日

**→ 本仓 M5 缺 "回撤持续期/恢复时间", 这正是资金曲线形状要回答的。**

---

## 2. 数据层: 期货数据对象的标准做法

### 2.1 `Data` 对象 (字典式接口)

```python
data.get_instrument_list()              # 品种列表
data.get_instrument_object_with_meta_data("SP500")
data.get_raw_price("SOFR")              # 后复权连续价
```

**品种元数据** (本仓期货腿缺):
```python
futuresInstrumentWithMetaData(
    instrument='MUMMY',
    meta_data=instrumentMetaData(
        Description='TSE Mothers Index',
        Pointsize=1000.0,      # 合约乘数 → 决定仓位价值
        Currency='JPY',
        AssetClass='Equity',
        Slippage=0.5,          # ★ 每手滑点
        PerBlock=50.0,         # ★ 每手固定费用
        Percentage=0.0,        # ★ 百分比费用
        PerTrade=0.0))         # ★ 每笔费用
```

**★ 本仓期货腿的成本模型只有"固定费率", 没有区分:**
- **PerBlock** (每手固定费用 —— 手续费按手数收)
- **PerTrade** (每笔费用 —— 冲击成本的粗略代理)
- **Percentage** (比例费用)
- **Slippage** (每手滑点)

**这直接影响可负担性测算**: 10~20 万本金买期货, 手续费按手算的话,
小合约比大合约划算得多。**本仓的低保证金品种池测算应该补这个维度。**

### 2.2 连续合约的拼接方法

> "back-adjusted price, formed from stitching adjacent contracts together using the **'panama' method**"

**Panama 方法**: 按成交量/未平仓量找主力合约, 然后按比例调整拼接。

**→ 本仓 `data/futures_daily` 需要核对是否用了同样的方法。**

---

## 3. 回测层: 配置驱动 + 参数估计

### 3.1 配置系统 (Configuration)

```python
# 1) 从字典创建
# 2) 从文件创建
# 3) 从预制系统创建
# 4) 从列表创建
# 5) 从 CSV 创建
```

**→ 本仓的策略是硬编码参数 (0.75/0.50/20/0.15/3.0), 没有配置化。**
这在做参数扫描和做"预注册实验"时是障碍。

### 3.2 ★ 参数估计 (Estimation) 流程

`Create a futures backtest which estimates parameters` —— 这正是本仓 M7 的
"参数稳健性"和"样本外"要做的事, 但 Carver 是**系统化**做的:

```
分块数据 (block decomposition) → 在块上估计参数 → 应用到下一块 → 滚动向前
```

**这是 walk-forward 的标准实现**, 本仓 S34/S38 用的也是这个思路
(训练 y-3..y-1, 预测 y), 但本仓是手写的, 没有框架化。

### 3.3 ★ 成本与滑点建模

Carver 的做法 (比本仓精细):
- 手续费按 **PerBlock / PerTrade / Percentage** 拆分
- 滑点按 **每手固定金额**
- **成本与波动率挂钩**: 波动率低时成交成本占比高, 需要调整

**→ 直接对应 ML4T 第 18 章的"成本分类"。**

---

## 4. 生产层: 从回测到实盘 (本仓 M9 的模板)

### 4.1 生产系统数据流

```
1. Getting prices          ← 取价
2. Generating desired trades ← 生成目标仓位
3. Executing trades         ← 执行
4. Getting accounting info  ← 账户核算
```

**★ 关键设计: 回测和实盘共用同一套代码路径。**
不是"回测一个引擎 + 实盘另一个引擎" —— 这是避免"回测好看实盘不一样"的核心工程手段。

**→ 本仓 M9 目前只有 ST 预警定时任务, 完全没有这一层。**

### 4.2 生产策略变更流程

`production_strategy_changes.md` —— **策略变更的记录与审批流程**。

**→ 本仓每次调参数都是直接改代码 + 重跑, 没有变更记录。**
这在"多重检验"的背景下尤其危险 (无法追溯哪些参数试过)。

### 4.3 Dashboard and Monitor

`dashboard_and_monitor.md` —— 监控面板。

**→ 本仓 M9 缺口。**

---

## 5. 本仓可直接抄的标准做法

| # | 做法 | 本仓状态 | 优先级 |
|---|---|---|---|
| 1 | **品种元数据** (乘数/币种/资产类别/**逐项费用**) | ⚠️ 只算了保证金 | **高** |
| 2 | **成本模型拆分** (PerBlock/PerTrade/Percentage/Slippage) | ❌ 只有固定费率 | **高** |
| 3 | **资金曲线形状** 评价 (非单期收益) | ❌ | **高** |
| 4 | **配置化** (参数与代码分离) | ❌ 硬编码 | 中 |
| 5 | **回测/实盘共用代码路径** | ❌ | 中 |
| 6 | **策略变更记录与审批** | ❌ | 中 |
| 7 | **持仓期限 (weeks) 显式建模** | ❠️ 期货腿有但未显式 | 低 |
| 8 | 监控面板 | ❌ | 低 |

---

## 6. ★ 最关键的一条: 本仓期货腿的成功可以被这套框架解释

Carver 的公式:
```
策略表现 ≈ 趋势信号强度 × 波动率目标利用效率 × 成本控制
```

本仓期货腿:
| 项 | 本仓取值 | 结果 |
|---|---|---|
| 趋势信号强度 | 商品46 品种的均线/动量 | ✅ **主力** |
| 波动率目标利用效率 | 目标波动 12% | ✅ |
| 成本控制 | 固定费率 | ⚠️ 可能是拖累项 |

**→ 下一步在期货腿上的改进方向应该是"成本模型精细化"**,
而不是继续找新信号。这是 ML4T 第 18 章 + Carver 的交集, 优先级最高。

---

## 7. 相关文档

| 文件 | 内容 |
|---|---|
| `docs/introduction.md` | 核心方法论 + 可运行示例 |
| `docs/backtesting.md` | 回测完整指南 (配置/数据/交易规则) |
| `docs/data.md` | 数据对象与存储 |
| `docs/production.md` | 实盘生产系统 |
| `docs/dashboard_and_monitor.md` | 监控面板 |
| `docs/production_strategy_changes.md` | 策略变更流程 |

# 书籍拆解 ⑨ —— 《vectorbt + zipline + backtesting.py》(回测工程三件套)

> 来源: `external/refs/quant_books/vectorbt` (43) + `zipline` (35) + `backtesting-py` (13) + `bt` (30)
> **本仓 M7 (评估与验证) 与 M1 (数据层) 的工程参考**

---

## 0. 为什么选它们

这四家是**回测框架的不同流派**, 合起来覆盖了本仓 M7 缺的三件事:
1. **参数扫描的系统化** (vectorbt)
2. **数据打包与版本化** (zipline)
3. **策略与执行的分离** (backtesting.py / bt)

---

## 1. vectorbt —— 参数扫描的工业标准

### 1.1 ★ 核心能力: 广播 (Broadcasting)

> "Two windows applied to two assets produce **four labeled result columns**."

```python
fast, slow = vbt.MA.run_combs(close, window=[3, 5, 10, 20], r=2)
portfolio = vbt.Portfolio.from_signals(close, ...)
# 一次算出 4×4=16 组 (快窗口×慢窗口×2资产) 的结果
```

**→ 本仓的参数扫描是手写 for 循环 (S36 的 h 网格、S42 的 w×ratio 网格)。**
vectorbt 的做法能把 S42 那种 **16 格子邻域扫描** 从几十分钟降到几秒。

### 1.2 ★ 鲁棒性测试: 三种分割器

```python
price.vbt.rolling_split(window_len=5, set_lens=(1,1), left_to_right=False)
price.vbt.range_split(...)      # 固定区间分割
price.vbt.expanding_split(...)  # 扩展窗口分割
```

**→ 本仓的 walk-forward 是手写逐年循环 (S34/S38)。**

**★ 但文档里有一句极重要的警告:**
> "They **do not fit a model or prevent leakage automatically**."

**→ 工具不保证没有泄漏, 泄漏仍需自己负责。本仓 S37 的"训练集留 gap"是
框架层做的事, vectorbt 不会替你做。**

### 1.3 可选 Rust 引擎

> "Optional: run only after installing the Rust extension."

**→ 本仓的 S39 (ML选股) 跑了 426 秒/次, 4 个算法跑了近 2 小时。
Rust 引擎能大幅提速参数扫描。**

### 1.4 信号工具 (Signal tooling)

`Portfolio.from_signals()` 接受买卖信号布尔矩阵, 自动处理:
- 成交价 (next/open/close)
- 手续费
- 滑点
- 初始资金
- 频率

**→ 本仓的 `build_constrained_backtest()` 是等价物, 但没有这些参数。**

---

## 2. zipline —— 数据 Bundle 设计 (M0/M1)

### 2.1 ★ Bundle 的定义

> "A data bundle is a collection of **pricing data, adjustment data, and an asset database**.
> Bundles allow us to preload all of the data we will need to run backtests and
> **store the data for future runs**."

**三个组成部分**:
| 组成 | 内容 | 本仓 |
|---|---|---|
| pricing data | 价格 | ✅ |
| **adjustment data** | **复权因子** | ⚠️ 有复权价, 无独立因子表 |
| **asset database** | **证券元数据** | ⚠️ 期货腿有部分 (乘数/币种), 股票没有 |

### 2.2 ★ 为什么要独立存 adjustment data

因为**复权价 + 因子 = 可复原任何口径**:
- 后复权价 (研究用)
- 不复权价 (判断涨跌停、实际成交价)
- 换手率 (用不复权成交量/自由流通股)

**→ 本仓的 `ohlc_wide.pkl` 只有复权价。**
如果要做"涨跌停幅度"或"真实成交额", 需要原始价。**这是一个潜在缺口。**

### 2.3 Bundle 版本化

`$ zipline bundles` 可以列出所有已注册的 bundle 及其时间戳。
**→ 每个 bundle 是一个快照, 回测结果可复现。**

**→ 这正是本仓 M10 缺的 "Recorder 式实验追踪" 的基础设施。**

---

## 3. backtesting.py —— 策略与执行的分离

### 3.1 Strategy 类的两段式

```python
class MyStrategy(Strategy):
    def init(self):        # 初始化: 指标预计算
        pass
    def next(self):        # 逐 bar: 生成订单
        pass
```

**→ 本仓是函数式 (一次算完整序列)。**
两段式的优势: `init` 只算一次, `next` 逻辑更接近实盘写法。

### 3.2 内置指标

`backtesting.py` 内置: 夏普 · **卡玛** · 索提诺 · **Omega** · **Profit Factor** ·
**SQN** (System Quality Number) · 平均持仓时间。

**→ 本仓缺 Profit Factor 和 SQN。**

### 3.3 ★ 交易记录

每笔交易自动记录: 入场/出场时间与价格、盈亏、**持仓天数**、胜负。

**→ 本仓 M7 缺 PnL-based 统计 (书05/书07 都强调), 这就是实现方式。**

### 3.4 参数热力图

```python
bt.optimize(strategy, ..., return_heatmap=True)
```

**→ 本仓 S36/S42 的参数邻域扫描是手写表格, 做成热力图能一眼看出稳健区。**

---

## 4. bt —— 多策略/多资产组合的框架

`bt` 的核心: **策略权重矩阵 + 目标权重再平衡**。
```
策略A: 目标权重 [30%, 30%, 40%]   按月再平衡
策略B: 目标权重 [50%, 30%, 20%]   按季再平衡
组合: 按比例混合 → 资产级目标权重
```

**→ 这正是本仓 M11 的三腿组合 (股票10%/期货70%/ETF20%) 需要的抽象!**
本仓现在是硬编码比例, 没有"策略 → 资产权重"的映射层。

---

## 5. 本仓可直接抄的标准做法

| # | 做法 | 来源 | 本仓状态 | 优先级 |
|---|---|---|---|---|
| 1 | **参数扫描广播化** (一次算 N×M 组合) | vectorbt | ❌ 手写循环 | **高** (S42 那种扫描很慢) |
| 2 | **参数热力图** 可视化 | backtesting.py | ❌ 表格 | 中 |
| 3 | **策略→资产权重映射层** | bt | ❌ 硬编码比例 | **高** (M11) |
| 4 | **交易流水 + 持仓天数** | backtesting.py | ❌ | 中 |
| 5 | **Profit Factor / SQN** | backtesting.py | ❌ | 中 |
| 6 | **独立复权因子表** (可复原任何口径) | zipline | ❌ 只有复权价 | 中 |
| 7 | **数据快照版本化** | zipline | ❌ | 中 (M10) |
| 8 | **Rust 加速参数扫描** | vectorbt | ❌ | 低 |

---

## 6. ★ 一个共同的警告 (三本书都强调)

**这些框架都不会自动防止泄漏。**

vectorbt 明确说: "They do not fit a model or **prevent leakage automatically**."

**→ 本仓的七道门 (尤其①无未来数据) 必须自己实现并保持。**
工具再好, 纪律在自己手里。

**这也是本仓与这些框架最大的不同**: 本仓的 `execution_timing_check.py`
(配对 t 检验)、前视审计清单、随机对照, 都是框架里没有的。

**→ **本仓的验证纪律是资产, 不是包袱。** 引入框架时要把这套纪律包在框架外面。

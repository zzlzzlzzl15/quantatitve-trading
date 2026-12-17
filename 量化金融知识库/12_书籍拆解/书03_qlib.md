# 书籍拆解 ③ —— 《qlib》(微软, 量化研究平台)

> 来源: `external/refs/quant_books/qlib` (145 个文档文件)
> **本仓 S19 已经用过它并证伪** (幸存者偏差 +6.66%/年), 但它的**工程设计**值得单独学。

---

## 0. 为什么选它

S19 的结论: qlib 因子超额 +22.99% (t=+8.96), 但**随机对照比模型还好**,
根因是**幸存者偏差**。

**→ qlib 自己怎么防止幸存者偏差?** 这才是本书拆解的价值:
**它有完整的时点数据库 (PIT) 和实验管理系统 (Recorder)**, 这正是本仓 M1/M7 缺的。

---

## 1. ★ PIT (Point-in-Time) 数据库 —— 直接命中本仓的核心风险

### 1.1 问题定义

> "In financial data (especially financial reports), the same piece of data may be
> **amended for multiple times** over time. If we only use the latest version for
> historical backtesting, **data leakage will happen**."

**→ 这正是本仓 S37 修的那类问题, 但 qlib 的解法更系统。**

### 1.2 qlib 的 PIT 文件格式

每个特征文件有 4 列:

| 列 | 含义 |
|---|---|
| `date` | **该报表的发布日期** (不是报告期) |
| `period` | 报告期 (如季度) |
| `value` | 数值 |
| `_next` | 下一期的值 (用于计算变化) |

**→ 关键设计: 按"发布日期"而非"报告期"索引。**
本仓的财务数据如果是按报告期索引的, 就存在同样的泄漏风险。

### 1.3 目标

> "to make sure user get the **right version of data at any historical timestamp**.
> It will keep the performance of **online trading and historical backtesting the same**."

**→ "线上交易与回测表现一致" 是本仓 M9 的目标, qlib 用数据层保证。**

---

## 2. ★ Recorder —— 实验管理 (本仓 M7/M10 的缺口)

### 2.1 qlib 的执行 (execution) 概念

一次 `qrun` = 一次 **execution**, 包含:
```
Data    → Loading / Processing / Slicing
Model   → Training and inference / Saving & loading
Eval    → Forecast signal analysis / Backtest
```

**★ Recorder 追踪整个 execution 的所有信息和产物 (artifacts)。**

### 2.2 本仓的对照

| qlib Recorder | 本仓 |
|---|---|
| 追踪每次 execution 的全部信息 | ⚠️ 只有 `reports/pattern_events/*.json` 结果 |
| 记录参数配置 | ⚠️ 参数在脚本里硬编码 |
| **记录试过的所有变体** | ❌ **没有统一清单** ← 这是多重检验缺口的根源 |
| 产物版本管理 | ❌ |

**→ 本仓 M10 记录的"18 个方向证伪"其实就是一个手工 Recorder。
应该做成系统化的, 否则以后会重复试已证伪的方向。**

---

## 3. 数据层标准 (M1)

### 3.1 标准数据流程

```python
data_handler_config:
    start_time / end_time        # 数据区间
    fit_start_time / fit_end_time # ★ 拟合区间 (与预测区间分离!)
    instruments: *market
```

**→ `fit_start_time` / `fit_end_time` 与 `start_time` / `end_time` 分离,
是 walk-forward 的标准配置方式。本仓 S34/S38 是手写实现的。**

### 3.2 数据处理链

```yaml
Data
  ├── Loading    ← 加载
  ├── Processing ← 归一化/去极值/缺失填充
  └── Slicing    ← 切分 (训练/验证/测试)
```

**→ 本仓的 `build_valid_mask()` 只做了第一步 (有效样本), 缺后两步。**

---

## 4. 组合与回测标准 (M3/M7)

```yaml
port_analysis_config:
    strategy:
        class: TopkDropoutStrategy
        kwargs:
            topk: 50        # 持股数
            n_drop: 5       # ★ 换手约束: 只换掉最差的 5 只
            signal: <PRED>
    backtest:
        start_time / end_time
        account: 100000000
```

### 4.1 ★ TopkDropout 策略 —— 本仓可以抄的换手控制

普通的 TopK 策略每次调仓换掉排名掉出前 K 的全部股票 → 换手极高。
**TopkDropout 每次只换掉最差的 n_drop 只**, 其余不动。

**→ 本仓 M3 是纯 TopK (每月全换), 换手是 S42 短周期信号失败的原因之一。
这个改法成本低, 值得测。**

### 4.2 回测配置

`account: 100000000` —— 回测的账户规模是**配置项**, 影响冲击成本假设。

**→ 本仓的股票腿回测没有明确的账户规模假设, 这在算可负担性时是个缺口。**

---

## 5. qlib 的其他标准组件 (对应本仓模块)

| qlib 文档 | 内容 | 对应模块 |
|---|---|---|
| `component/data.rst` | 数据层 | M1 |
| `component/model.rst` | 模型层 (GBDT/GRU/LSTM/ALSTM/TFT 等) | M2 |
| `component/strategy.rst` | 策略层 | M3 |
| `component/recorder.rst` | **实验管理** | M7/M10 |
| `component/report.rst` | 报告分析 | M7 |
| `component/meta.rst` | 元数据/标签 | M2 |
| `advanced/PIT.rst` | **时点数据** | M1/M7 |
| `advanced/alpha.rst` | alpha 因子研究 | M2 |
| `advanced/serial.rst` | 串行流程 (串行 vs 并行) | M10 |
| `advanced/task_management.rst` | 任务管理 | M10 |

---

## 6. ★ S19 的失败与 qlib 的关系 (重要反思)

S19 结论: qlib 因子超额 +22.99%, 但随机对照比模型好, 根因**幸存者偏差**。

**但现在看, 也许还有另一个原因:**

| 可能原因 | 本仓当时是否检查 |
|---|---|
| 幸存者偏差 (用了未来才知道的股票池) | ✅ 检查了 |
| **股票池选择本身是**用全样本优化出来的 | ❌ **没检查** |
| **因子值本身有前视** (qlib 标签/特征的时点问题) | ❌ **没检查** |
| 数据修订 (财报被修订) | ❌ **没检查** ← **PIT 问题** |

**→ 本仓 S19 的诊断可能不完整。** qlib 的 PIT 数据库正是为第 3、4 条准备的。

**建议**: 若要重测 qlib, 应该在**本仓自己的数据管道**上实现它的因子
(而不是直接用它的数据), 这样能把"数据问题"和"因子问题"分开。

---

## 7. 本仓可直接抄的标准做法

| # | 做法 | 本仓状态 | 优先级 |
|---|---|---|---|
| 1 | **PIT 数据库** (按发布日期索引财务数据) | ❌ | 中 (若做基本面) |
| 2 | **Recorder 式实验追踪** (记录试过的所有变体) | ❌ 只有结果 json | **高** |
| 3 | **配置驱动的研究流程** (fit/预测区间分离) | ❌ 硬编码 | 中 |
| 4 | **TopkDropout 换手控制** | ❌ 纯 TopK | **高** (成本低) |
| 5 | 回测账户规模作为配置项 | ❌ | 中 |
| 6 | 串行流程 (避免并行导致的随机性) | ⚠️ | 低 |

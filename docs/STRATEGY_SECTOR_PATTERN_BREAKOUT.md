# 板块形态突破策略 · 策略文档

> 策略 ID：`sector_pattern_breakout`
> 源码：[`strategies/sector_pattern_breakout.py`](../strategies/sector_pattern_breakout.py)
> 部署：`bash scripts/deploy_strategies.sh`
> 策略库：`/strategy-compare` 之外的「策略库」页面，标签 `形态 / 突破 / 板块 / 颈线`
> 版本：v1.1.1（2026-12-04）

---

## 0. 一句话

> **板块指数出现已验证的底部形态颈线突破时，在该板块的成分股里按动量选最强的；
> 板块出现已验证的顶部形态跌破时离场。**

信号取自**板块**，不取自个股 —— 因为个股层的形态突破已被证明没有 alpha。

---

## 1. 为什么信号取自板块而不是个股

这是本策略存在的全部理由。先看实证（[SHAPE_SCORE_POSITION_SIZING.md](SHAPE_SCORE_POSITION_SIZING.md)）：

| 层级 | 底部形态突破后的超额收益 | 结论 |
|---|---|---|
| **板块层** | walk-forward pooled **t = +4.73**，3/3 年同号 | ✅ 有 alpha |
| **个股层** | 全部显著跑输，最差 **t = -9.56** | ❌ 无 alpha |

个股层的完整结果（226,435 个事件 / 5,217 只个股，市值中性化基准）：

| 方向 | 形态 | 级别 | n | ex10 | t10 | ex20 | t20 |
|---|---|---|---:|---:|---:|---:|---:|
| bottom | double_bottom | minor | 27561 | -0.75% | **-9.56** | -0.81% | **-7.61** |
| bottom | cup_handle | major | 35082 | -0.38% | -6.05 | -0.59% | -7.03 |
| bottom | triple_bottom | grand | 17341 | -0.35% | -5.15 | -0.47% | -4.87 |
| top | double_top | major | 11773 | -0.59% | **-8.07** | -0.33% | -2.99 |
| top | double_top | grand | 1223 | -1.76% | **-7.25** | -1.73% | -5.63 |

**个股层唯一验证有效的形态用途是双顶回避**（major t=-8.07、grand t=-7.25）。
所以策略的两端是不对称的：

- **买点** → 来自板块层（板块指数出现底部形态突破）
- **卖点** → 来自板块层顶部形态 + 个股层双顶回避

---

## 2. 决策流程

```
┌──────────────────────────────────────────────────────────┐
│ 板块层：形态引擎扫描 710 个板块指数                          │
│   枢轴点 → 颈线 → 放量突破 → 事件                            │
│   输出 data/sector_pattern_signal/part.parquet              │
└───────────────────────┬──────────────────────────────────┘
                        │ pat_entry / pat_exit / pat_score
                        │ 按板块成分映射到个股 (81,072 条关系)
                        ▼
┌──────────────────────────────────────────────────────────┐
│ 引擎侧惰性特征 (matrix_feature)                            │
│   sector_pat_entry   任一所属板块当日有买点 → 1             │
│   sector_pat_exit    任一所属板块当日有回避 → 1             │
│   sector_pat_score   命中板块的形态分数最大值 (0~100)        │
│   sector_pat_frac    买点命中板块数 / 该股所属板块总数        │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│ 策略 compute_signals (个股面板 time × symbol)               │
│   入场 = sector_pat_entry                                  │
│          AND sector_pat_frac >= min_sector_frac            │
│          AND momentum_20d >= min_momentum_20d              │
│          AND tradable                                      │
│   出场 = sector_pat_exit AND tradable                      │
│   排序 = momentum_20d (0.6) + vol_ratio_5d (0.4)           │
└──────────────────────────────────────────────────────────┘
```

---

## 3. 参数

| 参数 | 默认 | 含义 | 备注 |
|---|---|---|---|
| `require_sector_entry` | **true** | 要求板块底部形态买点 | 关掉就退化成纯动量策略 |
| `min_sector_frac` | 0.0 | 最低命中板块占比 | 见 §5，偏斜问题的调节旋钮 |
| `use_sector_exit` | true | 板块顶部形态跌破时离场 | 个股层唯一验证有效的形态用途 |
| `require_momentum` | true | 要求 20 日动量为正 | 第 3 层选股 |
| `min_momentum_20d` | 0.0 | 最低 20 日动量 | |
| `require_tradable` | true | 要求当日可交易 | 排除停牌/涨跌停锁定 |

**固定参数**（不在 UI 暴露）：`STOP_LOSS = -0.13`、`MAX_HOLD_DAYS = 10`

- 止损 -13%：三层框架端到端回测的稳健平台是 -12%~-15%（四档全正），-13% 取平台中央。
  -15% → -16% 有断崖（+33.0% → +5.5%，只差 4 笔交易），不要用 -15%。
- 持有 10 日：与形态检验的持有期口径一致（事件研究主口径 ex10）。

---

## 4. 时序口径（无未来数据）

| 环节 | 时点 | 说明 |
|---|---|---|
| 枢轴点确认 | `pivot_at + right` | 枢轴发生在第 t 根，但要到第 t+right 根才能确认 |
| 颈线计算 | 由**已确认**的枢轴算出 | 不用未确认的枢轴 |
| 形态突破日 | `breakout_date` 收盘 | 信号在这一刻才可知 |
| 板块→个股映射 | 同日 | 成分关系是静态的 |
| **下单** | **T+1 开盘** | 由引擎统一处理，策略层不做 shift |

⚠️ 不要把信号日提前到 `formed_date`（形态几何形成日）—— 那是未来信息。

---

## 5. ⚠️ 已知问题

### 5.1 信号密度极度偏斜

用正确分母（ticker × 全部交易日 = 5,574,828）统计：

| 指标 | 值 |
|---|---|
| 任一板块买点 | 253,227 = **4.54%**（每只股票每年约 10.8 天） |
| 任一板块回避 | 298,893 = **5.36%** |

但**每日候选数分布极偏**：

| `min_sector_frac` | 有信号日 | 中位候选 | 最大候选 | 候选 > 全市场 30% 的日子 |
|---|---:|---:|---:|---:|
| 0%（默认） | 675 | 84 | 4,916（88%） | **40 天** |
| 10% | 657 | 26 | 4,685（84%） | 14 天 |
| 20% | 463 | 8 | 3,971（71%） | 2 天 |

**那 40 天是大盘级别底部**（2024-09-27、2023-01-30、2024-09-26、2026-05-13…），
当天几乎所有板块指数都出现底部形态突破 → 候选覆盖全市场 88%。
这种日子信号退化成「**市场见底了**」，**不含任何选股信息**，实际是动量排序在做全部工作。

**为什么默认还是 0.0**：调高 `min_sector_frac` 看起来能解决，但那是**看过这些数字之后**才定的，
属于选择偏误 —— 和被推翻的形态白名单是同一类错误。
等策略能真正跑起来后，用回测在训练窗内选这个阈值，再定默认。

### 5.2 买点高度依赖大盘状态，本策略未做状态过滤

[REGIME_CONDITIONAL_ANALYSIS.md](REGIME_CONDITIONAL_ANALYSIS.md) 的发现：

| 状态 | 底部形态逐年符号（5 年） |
|---|---|
| **S3 准备反弹** | **5/5 年为正**（t = +2.27/+1.61/+5.15/+3.57/+1.36） |
| S2 缩量见底 | **0/5 年为正** |
| S1 下跌中 | 2/5 年为正，幅度剧烈（-4.93% ~ +2.26%） |

状态过滤在**事件研究层面有效**（pooled t +2.78 → +4.73，逐年同号 1/3 → 3/3），
但**端到端回测反而变差**（+21.19% → +11.27%）。所以本策略没做状态过滤。

### 5.3 形态分数预测的是波动率，不是方向

| 目标 | 结果 |
|---|---|
| 分数 vs 未来 10 日波动率 | **稳定**（top 方向 `height_pct` 逐年 IC 5/5 为正） |
| 分数 vs 超额收益 | **逐年翻号**，walk-forward 选分测试年 IC 均值 **-0.0001** |

所以 `sector_pat_score` 在本策略里**只用于排序**，没有用它做方向择时。

### 5.4 板块层 alpha 的诚实口径

`pat_entry` / `pat_exit` 用的是 `signal_scorecard.py` 的白名单
（三尊底|major、双底|minor、双底|major 买；三重顶|minor、双顶|各档、三重顶|grand 避）。
**这个白名单是从含测试期的全样本挖出来的，含选择偏误。**

| 口径 | 三层框架 hybrid 总收益 |
|---|---:|
| 全样本白名单（含选择偏误） | +21.19% |
| **walk-forward 白名单（诚实）** | **-9.27%** |

板块层"有 alpha"这个结论本身在 walk-forward 口径下也会打折。

### 5.5 尚未回测

**本策略还没有跑过任何回测。** 原因是引擎侧的 4 个惰性特征
（`sector_pat_entry/exit/score/frac`）落地前，`compute_signals` 会抛
`unsupported matrix feature`。策略能加载、能搜到，但**不能运行**。

文档里所有收益数字都来自**事件研究**（板块层 22,289 个事件），
不是这个策略的实盘口径回测。**不要把事件研究的 t 值当成策略收益预期。**

---

## 6. 数据契约

### 6.1 `data/sector_pattern_signal/part.parquet`

19,170 行 / 685 个板块。由 `scripts/patterns/export_sector_signal.py` 生成。

| 列 | 类型 | 含义 |
|---|---|---|
| `sector` | str | 板块代码，如 `881101.TI` |
| `date` | Date | 信号日 = 形态**突破日**（收盘确认） |
| `pat_entry` | Int8 | 1 = 当日有**已验证**底部形态突破颈线 |
| `pat_exit` | Int8 | 1 = 当日有**已验证**顶部形态跌破颈线 |
| `pat_entry_raw` | Int8 | 1 = 当日有**任意**底部形态突破（未过白名单） |
| `pat_exit_raw` | Int8 | 1 = 当日有**任意**顶部形态跌破 |
| `pat_score` | Float32 | 形态分数 0~100 |
| `pattern` | str | 审计用：真正触发信号的形态 |
| `scale` | str | 审计用：minor / major / grand |

**审计列的坑**：同一（板块, 日期）可能命中多个形态，审计列必须取**真正触发信号**的那个，
不能只按分数取最高 —— 否则会出现「`pat_entry=1` 但 `pattern` 显示 `cup_handle`」
（杯状带柄不在买点白名单里），读表的人会误以为它是买点。已修，4,560 条 entry 行 0 违规。

### 6.2 `data/sector_constituents/part.parquet`

81,072 条关系 / 710 个板块 / 5,586 只个股。列：`sector`, `ticker`。

⚠️ **一只股票平均属于 14.5 个板块**（中位 12，最多 68）—— 同花顺概念+行业混合分类。
这是 §5.1 偏斜问题的根源。

⚠️ `ticker` **没有交易所后缀**（`000001`），而引擎的 `market.symbols` 带后缀（`000001.SZ`），
对齐时需要去后缀。

---

## 7. 复现

```bash
# 1. 生成板块信号表 + 成分表
.venv/bin/python scripts/patterns/export_sector_signal.py

# 2. 部署策略到 TSP 运行时目录 + 热重载 + 校验注册表
bash scripts/deploy_strategies.sh

# 3. 验证已注册
curl -s http://127.0.0.1:3018/api/strategies/sector_pattern_breakout | python3 -m json.tool
```

## 8. 相关文档

| 文档 | 内容 |
|---|---|
| [SHAPE_SCORE_POSITION_SIZING.md](SHAPE_SCORE_POSITION_SIZING.md) | 形态分数、选择偏误、状态过滤的完整证据 |
| [REGIME_CONDITIONAL_ANALYSIS.md](REGIME_CONDITIONAL_ANALYSIS.md) | 形态 × 大盘状态 |
| [ML_SHAPE_EXPERIMENT.md](ML_SHAPE_EXPERIMENT.md) | LightGBM 对照（样本外 IC 0.014，无泄漏） |
| [ABU_REFERENCE_NOTES.md](ABU_REFERENCE_NOTES.md) | 借鉴阿布量化的波动率度量 |
| [PATTERN_V2_BREAKOUT_VALIDATION.md](PATTERN_V2_BREAKOUT_VALIDATION.md) | 形态引擎 v2 的检验口径 |
| [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) | 项目整体架构 |

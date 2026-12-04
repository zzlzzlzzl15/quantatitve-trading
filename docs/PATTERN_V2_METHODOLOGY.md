# 形态策略 v2 —— 方法论梳理与落地

> 目的: 把外部收集到的形态方法论 (TA-Lib 归一化 / find_peaks 转折点 / 几何召回 /
> 精排打分 / 信号组合 / STUMPY 检索) **逐层对照本仓库的现状**, 明确哪些已经做过、
> 哪些已被证伪、哪些是真空, 然后据此搭出**并行**的 v2 形态策略。
>
> 结论先行: 六层里 **两层已经被本仓库自己的实验证伪** (精排层的 LightGBM、
> 检索层的点时 kNN), 一层存在**实现 bug** (头肩底的枢轴方向接反了),
> 两层已存在且质量尚可 (数据层的 ATR 自适应、结构层的左右窗口枢轴),
> 最后一层 (信号组合) 是空白 —— v2 把这三件事补上。

---

## 一、六层方法论逐层对照

| 层 | 外部方案 | 本仓库现状 | v2 决策 |
|---|---|---|---|
| **数据层** | 复权 OHLCV, 按 **ATR 归一化**, 消除价格量纲 | ✅ 已有 ATR 尺度自适应判据 (两极高度差 < 4×ATR、形态深度 ≥ 0.5×ATR)。**但 ATR 只用于「差多少算大」, 没用于「形状长什么样」** | 复用 ATR 口径; 形状层改用 **z 标准化 + 时间重采样** (见 §三) |
| **结构层** | PIP 或 `find_peaks` 抽转折点 (可配 czsc 分型笔) | ✅ 已有左右窗口枢轴 (`pivots.py`), 三级别各用不同窗口 (2/3、3/5、5/8) | ⚠️ **发现一个真 bug**: 头肩底的肩/头接到了枢轴**高点**上 (与教科书相反) → 板块层 **0 条事件**。已修正 (见 §二) |
| **召回层** | 几何规则识别候选形态, **参数放宽, 保证高召回** | ⚠️ 判据又严又少: 17 个 (形态×级别) 组合, 17 个都不可靠 | ✅ v2 新增 **`wide` 档** (价差/反弹/颈线斜率/ATR 全部放宽), 事件数 ×2; 召回与精排**分层**, 不再一条判据走到底 |
| **精排层** | 特征化 (对称度/颈线斜率/突破幅度/量比/均线位置) + XGBoost/LightGBM 打分 | ❌ **已做并被证伪** (docs/ML_SHAPE_EXPERIMENT.md): 训练内 IC 0.77~0.89 → 样本外 **0.014**; top-20 t=+0.29, 与随机零假设 p=0.754 | ❌ **不接 ML**。精排改由「**规则 + 等风险**」承担 |
| **事件层** | 信号用 `signals_all / any / not` 组合成事件 (czsc 抽象) | ❌ 空白 —— 判据散落在评分卡常量、导出脚本、回测脚本三处 | ✅ 新增 `signal_ops.py` (czsc 风格组合) + `v2_rules.py` (命名规则集) |
| **检索层** | STUMPY 做「当前形态在历史上的相似片段及其后续收益分布」 | ❌ 空白 | ⚠️ **做了 POC, 方向上不可用** (见 §四)。保留为**人工复核工具**, 不进交易路径 |

### 关键判断

六层里真正「空」的只有 **事件层** 和 **检索层**; 而**精排层是本仓库花大力气证伪过的**。
所以 v2 的重心不该放在「换一个更强的打分模型」, 而应该放在:

1. **修 bug** —— 让形态引擎真的能识别它声称能识别的形态;
2. **放宽召回** —— 把漏掉的形态捞回来;
3. **口径诚实** —— 白名单改成 walk-forward, 信号表本身即样本外;
4. **认清形态层的边界** —— 只做回避与等风险, 不做方向择时。

---

## 二、结构层: 头肩底检测器的枢轴方向 bug

### 现象

`head_shoulder_bottom` 在板块层 **0 条事件** (docs/PATTERN_TAXONOMY.md §2 早就记为待办),
而它的镜像 `inverse_head_shoulders` 有 29/48 条 —— 一个教科书里最经典的底部形态,
在整个引擎里是**空的**。

### 根因

教科书语义:

- **头肩底**: 肩/头/肩是三个**低点** (头最低), 颈线连接中间两个**反弹高点**;
- **倒头肩**: 肩/头/肩是三个**高点** (头最高), 颈线连接中间两个**回落低点**。

而 `detectors/head_shoulder.py` 写的是:

```python
peak_cands = pivot_highs if is_bottom else pivot_lows   # ← 两个分支都接反了
neck_cands = pivot_lows if is_bottom else pivot_highs
```

底部形态去**高点**里找「肩和头」, 并且要求「头比两肩更低」——
这在数学上只能匹配到「三个高点里最低的那个」, 与头肩底毫无关系。

### 为什么单元测试没抓到

合成夹具 `synth.build_head_shoulder_bottom()` 返回的是
`(closes, pl=颈线点, ph=肩/头/肩)`, 测试里按**旧语义**手工交换了这两个列表:

```python
# 旧测试
hit = detect_head_shoulder(c, h, l, ph, pl, key=INVERSE_HEAD_SHOULDER)   # ← 交换过
```

于是夹具与实现互相印证, 永远是绿的; 但**真实行情**里枢轴来自
`find_pivots` 的实际高低点, 语义对不上 → 永远匹配不到。

### 修正

```python
peak_cands = pivot_lows if is_bottom else pivot_highs
neck_cands = pivot_highs if is_bottom else pivot_lows
```

并同步把夹具调用换回教科书顺序。修正后同批 710 个板块:

| 形态 | 修正前 (板块层) | 修正后 |
|---|---:|---:|
| `head_shoulder_bottom` | **0** | **3,242** |
| `inverse_head_shoulders` | 8,369 | 7,384 |
| 合计突破事件 | 22,382 | **33,570** (+50%) |

> v1 的事件文件 `reports/pattern_events/sector_breakouts.parquet` **保持不动**,
> 修正版另存为 `sector_breakouts_v1fix.parquet`, v1 的结论可原样复现。

---

## 三、召回层与描述子

### `wide` 档 (宽松几何, 高召回)

`scripts/patterns/detectors/profiles.py` 定义了两档, `default` 完全保持 v1 口径:

| 参数 | `default` (v1) | `wide` (v2 召回层) |
|---|---:|---:|
| `price_tol` 两极值价差 | 0.05 | 0.08 |
| `min_rebound` 中间反弹幅度 | 0.08 | 0.05 |
| `max_neckline_slope` 颈线相对斜率 | 0.012 | 0.020 |
| `atr_mult_max` 两极值高度差上限 | 4.0 ATR | 6.0 ATR |
| `atr_mult_min` 两极值高度差下限 | 0.5 ATR | 0.3 ATR |
| 头肩 `min_depth` / `symmetry_tol` | 0.08 / 0.25 | 0.06 / 0.32 |
| 杯柄 `arc_r2` / `min_depth` / `handle_min` | 0.75 / 0.10 / 0.03 | 0.65 / 0.07 / 0.02 |

**只改几何判据的松紧, 不改任何时序逻辑** —— 枢轴确认滞后、突破确认、
形态失效检查全部照旧, 所以「宽松」不引入未来函数。

### 描述子 (检索层用)

`scripts/patterns/retrieval.py` 构造三段描述子, 每段各自 z 标准化后除以 √L,
使每段的平方范数恒为 1 —— 各段权重在欧氏距离里自动相等, 不需要手工调参:

| 段 | 维度 | 内容 |
|---|---:|---|
| `shape` | 20 | 形态形成日 → 突破日的收盘路径, **按时间重采样**成 20 点 (双底是 U, 头肩是 W) |
| `action` | 20 | 突破前 40 根的收盘路径 |
| `ctx` | 5 | mom20 / mom60 / 振幅20 / 量比 / 距 60 日高点距离 |

---

## 四、检索层 POC: 方向上不可用 (负面结论)

> 脚本: `scripts/patterns/retrieval_poc.py`
> 结果: `reports/pattern_events/retrieval_poc.parquet`

假设: 「这个 (形态, 级别) 好不好」依赖上下文, 所以应该问
「**历史上形态 + 上下文都相似的、且标签已经走完的样本, 当时怎么走的**」。

实现 = 点时 kNN 条件均值:

```
ret_score(i) = Σ_j w_j · ex_10(j) / Σ_j w_j,   w_j ∝ 1/(d(i,j) + ε)
j 必须满足 ready_date(j) ≤ query_date(i)   ← 标签点时可知的硬约束
```

### 结果

**方向上: 没有信号。**

| 口径 | 合并 OOS IC | Q5-Q1 超额价差 | 日频 top-20 | 随机零假设 | p |
|---|---:|---:|---:|---:|---:|
| bottom (买点) | -0.0052 | -0.065% (t=-0.52) | -0.284% (t=-5.22) | -0.285% ± 0.022% | **0.480** |
| top (回避) | -0.0844 | **-0.807% (t=-5.54)** | — | — | — |

- 日频 top-20 与随机零假设**完全一致** (p=0.48) —— 检索分数没有排序能力;
- 逐年 IC: -0.078 / -0.106 / -0.019 / +0.035 / +0.044 —— **符号翻号**, 与 v1 白名单同样的毛病;
- 超参 (mode/k/ctx_weight/shrink) 在训练窗选出来的, 样本外 IC 从 +0.026 变成 **-0.044** ——
  **选参也不泛化**;
- 唯一稳定的是**回避方向**: 顶部形态里分数越高 → 后续越差 (4/5 年同号),
  这与「形态层唯一站得住的是回避」这一既有结论一致, 但增量有限;
- 分数与未来波动率的 IC 也翻号 (+0.035 / -0.001 / -0.025), 连 v1 已知的
  「分数预测波动率」都没复现。

### 结论

**检索层不进交易路径。** 保留为**人工复核工具** (用户原始设想里它本来就是
「作为人工复核依据」), 用途是: 看到一个新形态时, 找出历史上相似的片段, 给出它们
后续的收益分布 —— 这是**证据展示**, 不是**信号生成**。

> 顺带说明: 精排层 (LightGBM) 与检索层 (点时 kNN) 都失败, 说明问题不在
> 「模型不够强」, 而在**目标变量里不存在这些特征能抓的稳定成分**。
> 形态层能稳定预测的只有**波动率** —— 这与 v1 的既有结论一致。

---

## 五、事件层: czsc 风格的信号组合

`scripts/patterns/signal_ops.py` 提供 `Signal` 对象与 `&` `|` `~` 运算符,
以及 `signals_all` / `signals_any` / `signals_not`。
`scripts/patterns/v2_rules.py` 把 v2 的规则集定义成**命名对象**:

| 规则 | 含义 |
|---|---|
| `entry_walkforward` | 底部突破 **且** (形态, 级别) 在**当年**的 walk-forward 买入白名单里 |
| `exit_walkforward` | 顶部跌破 **且** (形态, 级别) 在**当年**的 walk-forward 回避集合里 |
| `entry_any` / `exit_any` | 任意底部突破 / 任意顶部跌破 (召回层上限, 对照组) |
| `entry_volume_confirmed` | 任意底部突破 **且** 放量确认 |

每条规则带**可审计的名称链** (`all(bottom, in_buy_whitelist)`), 命中量可一键统计。

### 为什么要这一层

v1 的判据散在三处 (评分卡常量 / 导出脚本 / 回测脚本), 改一个判据要同时改三处,
很容易出现「研究口径与生产口径不一致」。v2 把它收敛到一处。

---

## 六、五个坑的处置

| 坑 | 处置 |
|---|---|
| **形态确认引入未来函数** (用后面的 K 线确认前面的形态) | 枢轴点 `confirmed_at = pivot_at + right`; 形态识别只用**已确认**的枢轴; 买点固定为**突破日收盘**确认, T+1 开盘成交; 检索层的邻域标签额外要求 `ready_date ≤ query_date`。三处都有单测 |
| **参数扫描导致过拟合** | 召回层放宽的档位是**先验设定**的, 不是扫出来的; 精排层的 ML 已被证伪并**不接入**; 白名单一律走 walk-forward; 超参选择只在训练窗内做, 并与随机零假设对比 |
| **样本极度不均衡** | 事件层按 (方向, 形态, 级别) 分组; 每日 top-20 与**全局 top-20** 都算, 并各自配随机零假设 —— 日频 top-20 本身带负偏误 (事件少的交易日被过度加权), 不与零假设比就没意义 |
| **幸存者偏差** | 板块指数是同花顺行业+概念分类的**当前快照**, 归属关系按快照回溯全历史 —— 这是数据本身的点时局限, 已在引擎侧注释与本文档记录; 个股层用全历史含退市股票池 |
| **A 股 T+1 与涨跌停** | 信号在 T 日收盘产生, T+1 开盘成交; 一字涨停买不进、一字跌停卖不出、停牌不可成交, 由引擎统一处理; **止损被移除** (13% 止损在 T+1 下是净负值: 100% 的止损笔比 -13% 更差) |

---

## 七、v2 的实际形态

```
板块日线 (710 个)
   │
   ├─ 结构层: find_pivots (三级别各自的窗口)          [已修正头肩底方向]
   │
   ├─ 召回层: 几何检测器 (wide 档) → formed 形态
   │      └─ 颈线突破确认 (收盘破颈线) → breakout 事件
   │
   ├─ 规则层: 逐组裁定 (H=10, 市值中性前=等权基准)
   │      └─ walk-forward 白名单 (每年只用该年之前的数据挖)
   │
   ├─ 事件层: signal_ops 组合 → 日频信号表
   │      (v2 独立目录 data/sector_pattern_signal_v2/)
   │
   └─ 引擎侧: 惰性特征 sector_pat_v2_entry/exit/score/frac
          └─ 策略 strategies/sector_pattern_v2.py
                 └─ 板块成分股里**反向动量**选股 (买超跌)
```

### 与 v1 完全并行

| | v1 | v2 |
|---|---|---|
| 事件文件 | `reports/pattern_events/sector_breakouts.parquet` | `reports/pattern_events/v2/sector_breakouts.parquet` |
| 信号表 | `data/sector_pattern_signal/` | `data/sector_pattern_signal_v2/` |
| 引擎特征 | `sector_pat_entry/exit/score/frac` | `sector_pat_v2_entry/exit/score/frac` |
| 评分卡 | `scripts/patterns/signal_scorecard.py` | `scripts/patterns/signal_scorecard_v2.py` |
| 策略 | `strategies/sector_pattern_breakout.py` | `strategies/sector_pattern_v2.py` |

两套可以同时挂在引擎里互不干扰。

---

## 八、复现清单

```bash
# 1) 生成 v2 事件 (wide 档 + 修正后的检测器)
.venv/bin/python scripts/patterns/backtest_breakouts.py --scope sector --profile wide \
    --out reports/pattern_events/v2/sector_breakouts.parquet

# 2) 逐组裁定 + walk-forward 白名单 + Bootstrap + 生成 v2 评分卡
.venv/bin/python scripts/patterns/validate_v2_patterns.py

# 3) 导出 v2 信号表 (walk-forward 白名单烘进表里)
.venv/bin/python scripts/patterns/export_sector_signal_v2.py

# 4) 检索层 POC (负面结论)
.venv/bin/python scripts/patterns/retrieval_poc.py

# 5) 端到端回测 (v1 / v2 对照)
.venv/bin/python scripts/patterns/e2e_backtest.py --mode pattern \
    --events reports/pattern_events/v2/sector_breakouts.parquet \
    --scorecard-module scripts.patterns.signal_scorecard_v2 \
    --scorecard-json reports/pattern_events/v2/yearly_whitelists.json

# 6) 部署策略到面板
scripts/deploy_strategies.sh
```

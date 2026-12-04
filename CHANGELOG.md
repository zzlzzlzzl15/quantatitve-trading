# 更新日志 / Changelog

本项目版本号语义：主版本.功能版本.修订号。

## v1.1.1（2026-12-04）

「形态分数控仓 + 市值中性化基准 + **推翻 v1.1.0 的白名单结论**」。

### ⚠️ 推翻的旧结论（最重要）

v1.1.0 与 `docs/STRATEGY_E2E_VALIDATION.md` 声称"形态信号没有过拟合"
（hybrid **+21.18%**）。**该结论不成立**：形态白名单是从**含测试期的全样本**
挖出来的（2024-2026 占样本 74%），属于选择偏误。

把白名单放进 walk-forward（每年只用该年之前的数据挖）后：

| 模式 | 全样本白名单 | walk-forward 白名单 | 差异 |
|---|---:|---:|---:|
| momentum | -15.00% | -15.00% | — |
| hybrid | +21.19% | **-9.27%** | **-30.46pp** |
| pattern | +11.19% | +8.98% | -2.21pp |

旧文档已标注作废并保留原文（判断痕迹比干净的结论更有用）。

### 一、市值中性化基准

- 新增 [scripts/patterns/size_neutral.py](scripts/patterns/size_neutral.py)。
- **流通股本反推**：`float_shares = volume × 10000 / turnover_rate`
  （`volume` 单位是手）。实测校验：工商银行 2696.1 vs 实际 2694 亿股 /
  贵州茅台 12.50 vs 12.56 / 宁德时代 42.61 vs 44 / 平安银行 194.06 vs 194。
- 历史市值 = 当前流通股本 × 历史收盘价，按交易日分 10 个规模组；
  事件只跟**同规模组等权**基准比，彻底消除市值因子暴露。
- ⚠️ 已知局限：用当前股本回溯历史会低估历史上股本更小的股票；
  对**分组排序**影响有限，绝对市值偏大。

### 二、形态分数 → 等风险仓位（按分数控仓）

- 新增 [scripts/patterns/shape_score.py](scripts/patterns/shape_score.py)。
- 分数 = `formed_quality / volume_ratio / height_pct / volume_confirmed`
  四者的**当日横截面分位**均值（0~100）。用分位而非原始值，是因为颈线高度、
  量比的绝对水平随市场状态漂移。
- **核心实证：分数稳定预测未来波动率，不预测方向。**
  - 分数 vs 未来 10 日波动率：top 方向 `height_pct` 逐年 IC
    **5/5 为正**（+0.427/+0.214/+0.049/+0.169/+0.159）；
    bottom 方向 composite 4/5 为正。
  - 分数 vs 超额收益：逐年翻号；walk-forward 选分的测试年 IC 均值 **-0.0001**。
- 因此用法是**等风险配置**：`权重 ∝ 1 / 预测波动率`。
  波动率映射表按年滚动拟合，拟合窗口严格早于应用窗口（无未来数据）。
- 回测开关 `--position-sizing shape_risk`：
  walk-forward 口径 -9.27% → **-8.47%**（形态信号生效的 2025/2026 各 +0.77pp/+0.39pp）。

### 三、状态条件化（可选开关，默认不启用）

- 新增 [scripts/patterns/regime_conditional.py](scripts/patterns/regime_conditional.py)
  与 [docs/REGIME_CONDITIONAL_ANALYSIS.md](docs/REGIME_CONDITIONAL_ANALYSIS.md)。
- **事件研究层面有效**：底部形态在 **S3 准备反弹**状态下 **5/5 年为正**，
  S2 缩量见底 **0/5 年为正**。walk-forward 状态过滤把 pooled t
  从 +2.78 提到 **+4.73**，逐年同号从 **1/3 变 3/3**。
  `abs` 规则（无方向约束）在 2025 折翻号 → **判据必须方向一致**。
- **但端到端回测无效**：+21.19% → +11.27%。原因是事件池的平均超额 ≠
  可交易收益，且信号最强的 2024 年在 walk-forward 白名单下挖出空集。
- 回测开关 `--regime-filter-json`（缺失年份默认 `drop`，保守不交易）。

### 四、机器学习对照

- 新增 [scripts/patterns/ml_shape_model.py](scripts/patterns/ml_shape_model.py)
  与 [scripts/patterns/ml_shape_model_audit.py](scripts/patterns/ml_shape_model_audit.py)。
- LightGBM walk-forward：训练内 IC 0.77~0.89 → **样本外 IC 0.014**（与随机无异）。
- 逐位一致性审计（独立 pandas 实现 + 突破日截断）**60/60 通过 → 无泄漏**，
  负结论不是假象。
- 特征重要性 top 全是市场状态类，`pattern`/`scale` 的 gain 垫底。

### 五、借鉴阿布量化 abu（GPL-3.0，只读不抄）

- 新增 [docs/ABU_REFERENCE_NOTES.md](docs/ABU_REFERENCE_NOTES.md)
  与 [scripts/patterns/wave_zscore.py](scripts/patterns/wave_zscore.py)。
- abu 的 "wave" 是**波动率度量**不是 K 线形态 —— 与本项目独立得到的结论一致。
- abu 用**时间序列 z-score**（`score = 0.5 + z/2`，1 年历史，42/84/126 多尺度）；
  本项目用**横截面分位**（缺陷：依赖当天有多少个事件）。
- 对比（预测未来波动率，IC 均值）：

  | 方向 | abu 时间序列 z | 本项目横截面分位 |
  |---|---:|---:|
  | top | **0.252**（4/4 同号） | 0.052 |
  | bottom | 0.050，**2024 年 IC=-0.500 反向** | 0.239 |

  **top 方向 abu 明显更好；bottom 方向更危险** —— 预测反了比不预测更糟。
- ⚠️ "top 用 abu / bottom 用横截面"这个方向性选择**尚未做 walk-forward 验证**，
  属元层面选择偏误，默认仍用 `combined`（不挑选）。

### 六、面板

- 形态扫描页新增 **形态分数**（0~100）与 **风险权重** 两列。
- `export_to_tsp_extdata.py` 导出时在**全部**形态事件上计算横截面分位
  （不能只在最近 30 天里算，否则分数退化成"最近 30 天的相对排名"）。

### 七、关键负面结果（如实记录）

- 17 个 (形态 × 级别) 组合只有 **1 个**符号逐年稳定（`cup_handle|minor`，稳定为负）。
- Bootstrap：随机抽 5 个顶部形态也能得到 t≈-5.7，"顶部突破后跑输"是普遍效应，
  不是形态选择的功劳。
- **动量层本身亏损**（-15.00% vs 基准 +13.96%）—— 目前最大的问题，尚未排查。

### 测试

- `pytest scripts/patterns/tests/ -q` → **47 passed**
- 前端 `vitest run src/custom/pattern-scan/Page.test.tsx` → **4 passed**

## v1.1.0（2026-12-03）

「形态引擎 v2 + 面板内形态扫描」。在 v1.0.0 的数据底座上,
把日本蜡烛图经典形态做成**可检验、可交易、可在面板里直接看**的模块。

### 一、形态引擎 v2（颈线理论 + 尺度自适应）

- 新增 [scripts/patterns/](scripts/patterns/)：完整的形态识别与突破回溯引擎。
  - `pivots.py` —— 枢轴点引擎。`confirmed_at = pivot_at + right`,
    **确认滞后于枢轴本身**, 这是全链路"无未来数据"的地基。
  - `geometry.py` —— 颈线拟合、对称性、圆弧拟合优度、量能分布、ATR 序列。
  - `detectors/` —— 双底/三尊底/头肩(倒头肩)/杯状带柄/潜伏底/圆弧底/突破。
  - `breakout.py` —— 颈线突破检测, 按 **minor / major / grand** 三级规模
    各自使用独立枢轴窗口 (2/3, 3/5, 5/8)。
- **尺度自适应 (ATR)**: 形态高度一致性判据改用 `|p1-p2| < 4×ATR`、
  深度判据改用 `≥ 0.5×ATR`, 随标的波动率自动缩放。
  这是本次最关键的一步 —— 它把 **minor 级双底从"无信息"翻转为"显著正向"**。
- **无未来数据**: T 信号 / T+1 开盘成交; 枢轴确认滞后; 事件按突破日去重;
  涨跌停不可成交; 退市核销。

### 二、事件检验与评分卡

- [scripts/patterns/validate_breakouts.py](scripts/patterns/validate_breakouts.py)：
  板块层 **22,987 个颈线突破事件**的事件研究 (相对全市场等权基准,
  5/10/20 日期限, 含双边成本 0.31%)。
- [scripts/patterns/signal_scorecard.py](scripts/patterns/signal_scorecard.py)：
  **经检验的 (形态 × 级别) 白名单唯一来源**。
  - 有效买入: (三尊底,major) t=+4.12 / (双底,minor) t=+3.13 / (双底,major) t=+2.24
  - 硬过滤回避: (三重顶,minor) t=-6.75 / (双顶,grand) t=-6.50 /
    (双顶,major) t=-4.61 / (双顶,minor) t=-3.61 / (三重顶,grand) t=-2.50
  - 明确无效: 杯状带柄全部级别 (major 20日 -0.44%, t=-4.30)
- 结论: **有效性强烈依赖 (形态 × 级别) 组合**, 按形态一刀切会全错。
- 个股层 510,335 个事件检验: 圆弧底 +1.09% (t=+7.54) 保留;
  双顶 -0.20% (t=-4.64) 回避; 潜伏底 -0.87% (t=-3.39) 剔除;
  杯状带柄/双底/三尊底无信息。
- 指数层形态检验: **负面结论, 不接入状态机** (18 组检验全部 |t|<2.35,
  且 83% 与既有状态重合)。

### 三、面板内「形态扫描」功能页

- 新增 TSP 自定义页 `frontend/src/custom/pattern-scan/`：
  左侧导航「形态扫描」, 路由 `/pattern-scan`。
  - 数据来自 ext-data 表 `ext_pattern_scan`
    (由 [export_to_tsp_extdata.py](scripts/patterns/export_to_tsp_extdata.py) 生成)。
  - **「验证」列**: 逐行标注 已验证 / 未验证, 与评分卡白名单一致。
  - **「仅已验证信号」开关默认开启**, 避免用户拿未检验的形态当决策依据。
  - 买入候选 / 回避双页签, 级别筛选, 放量确认筛选, 颈线/突破价/形态高度/量比明细。
- 单元测试 4 例 (vitest), 覆盖 已验证/未验证 两类数据与筛选联动。

### 四、三层框架端到端回测

- 新增 [docs/STRATEGY_E2E_VALIDATION.md](docs/STRATEGY_E2E_VALIDATION.md)：
  10 万元规模，把「大盘状态机 → 板块形态筛选 → 个股精选」接起来实测。
- `scripts/patterns/e2e_backtest.py` 新增 `--mode`:
  - `momentum` 纯基线（完全不碰形态信号）/ `pattern` 只买已验证信号板块 /
    `hybrid` 形态加权 + 动量排序
- 接入评分卡白名单：只有通过统计检验的 (形态 × 级别) 才参与板块打分，
  已验证的顶部形态作为硬剔除项。
- **主结果**（2022-06 ~ 2026-12, 1093 交易日, 10 万资金, 止损 -13%）:

  | 打法 | 总收益 | 夏普 | 最大回撤 |
  |---|---:|---:|---:|
  | 纯动量 | -18.94% | -0.27 | -41.07% |
  | 纯形态 | +9.74% | 0.24 | -24.02% |
  | **形态+动量** | **+21.18%** | **0.45** | **-19.81%** |
  | _同期基准_ | _+13.77%_ | _0.25_ | _-44.72%_ |

- **形态信号是全部收益来源**: 相对纯动量 +40pp; 相对基准回撤少 24.9pp。
- 样本内外切分验证通过 (前一半 +9.7% vs -18.9%, 后一半 +33.0% vs +17.0%)。
- 诚实结论: 5 年只有 2 年为正, 年化 4.5%, 价值在**回撤控制**而非盈利。

### 五、性能与工程修复

- 形态回溯提速 **5-8 倍** (单板块 5.7s → 0.7-1.4s; 全市场 68min → ~7min)。
  - 圆弧拟合降采样 (≤40 点); ATR 预计算后传入检测器;
    只在**出现新枢轴的日子**做检测 (而非每日全量重扫)。
- 个股回溯支持**分片落盘 + 断点续跑** (`--shard-dir/--resume`)。
- 修复多个 Polars API 兼容 bug (详见下方"已知问题修复")。

### 六、已知问题修复 (本轮)

回测脚本此前**根本跑不出正确结果**, 一并修掉:

- `e2e_backtest.py`:
  - **未来函数** —— 板块打分喂的是全历史, 没用 `date <= T` 过滤
  - **Polars group_by 迭代产出元组键** → `m in stock_groups` 恒为 False → 一笔单不开
  - `bool(DataFrame)` 抛 TypeError; NAV 归一化后又被除一次 capital (总收益显示 -100%)
  - `compute_sector_scores` 函数名不匹配 → NameError
- `backtest_breakouts.py`:
  - 分片只写了**最后一个标的**的行 → 28 个分片只剩 28 只标的的数据
- 新增 `scripts/patterns/validate_pattern_scale.py`: 逐 (形态×级别) 出 n/ex/t/胜率。

### 七、文档

- [docs/STRATEGY_E2E_VALIDATION.md](docs/STRATEGY_E2E_VALIDATION.md) —— 三层框架端到端回测报告
- [docs/PATTERN_V2_BREAKOUT_VALIDATION.md](docs/PATTERN_V2_BREAKOUT_VALIDATION.md)
  —— 颈线突破检验报告 (含尺度自适应带来的结论翻转对照)。
- [docs/PATTERN_V2_NECKLINE_DESIGN.md](docs/PATTERN_V2_NECKLINE_DESIGN.md) —— 颈线理论设计。
- [docs/PATTERN_OPEN_SOURCE_SURVEY.md](docs/PATTERN_OPEN_SOURCE_SURVEY.md)
  —— GitHub 开源形态识别项目调研 (stock-pattern / precise-patterns / pt-lib)。
  借鉴其 ATR 尺度判据与多周期枢轴思路, **代码全部自实现**, 未复制 GPL 源码。
- [docs/SECTOR_BREAKOUT_STRATEGY_REQ.md](docs/SECTOR_BREAKOUT_STRATEGY_REQ.md)
  —— 三层策略框架需求 (大盘状态机 → 板块筛选 → 个股精选)。

---

## v1.0.0（2026-11-30）

首个正式版本。围绕「本地免费数据 → 面板集成 → 小资金可执行策略 → 严格无未来函数回测」
形成完整闭环。

### 一、数据底座（Tick Stock Panel 集成）

- 引入 [Tick Stock Panel（TSP）](external/tick-stock-panel/) 作为行情/回测/监控面板，
  并同步至最新版本；同目录引入 QuantMind。
- 全历史全 A 日线：akshare 采集 5870 只（**含已退市**，防幸存者偏差），
  2010 年至今，前复权价 + 不复权 raw 价 + 成交额，导入 TSP parquet。
- 财务数据：东财 datacenter 四张报表 + 业绩指标，约 22 个报告期。
- 除权因子：由前复权因子反推事件级 ex_factor，与官方 enriched 端到端校验一致。
- 数据质量：开盘价修复、enriched schema 对齐、日线质量检查等脚本。

### 二、免费行情源（零 API Key）

- 新增 [scripts/market_adapter/](scripts/market_adapter/)：把新浪财经（腾讯兜底）
  免费行情包装成 TSP 自定义 HTTP 数据源，提供
  **实时行情 / 五档盘口 / 分钟K / 全量分钟** 四项盘中数据。
  - 全市场 5600+ 只快照约 1-3 秒；成交量手、成交额元、涨跌幅小数制对齐面板契约。
  - launchd 托管（`com.zzl.market-adapter`）：开机自启、崩溃自动重启。
- 数据源能力矩阵 **7/7 可用**：日K(TickFlow) / 实时·五档·分钟·全量分钟(免费源) /
  除权·财务(本地)。
- 接入同花顺 fuyao Key 后，实时/除权/财务可切官方源；
  并修复 fuyao 快照不返回股票名称的问题（本地维表匹配填充）。
- 日K自动同步：[auto_sync_daily.py](scripts/market_adapter/auto_sync_daily.py)
  + launchd（开机补缺口、工作日 15:45/20:00 各一次），解决面板原生只在 15:35
  定时同步、错过不补的问题。
- 概念/行业扩展数据可一键获取（fuyao 同花顺接口）。

### 三、小资金（10 万级）策略研究

- 新增 [scripts/stock_rotation_backtest.py](scripts/stock_rotation_backtest.py)：
  严格无未来函数的 A 股周/月/季频回测引擎。
  - **T 日信号、T+1 收盘成交**；一字涨跌停/停牌不可成交；连续停牌按退市核销；
    整手 100 股；双边佣金+印花税+滑点。
  - 全历史含退市股票池；价格用前复权、涨跌停用不复权 raw 价。
  - 因子：20/60/120 日动量、12-1 月动量、60 日低波动；可选 200 日线趋势过滤
    与沪深300 大盘择时。
- 结论见 [STOCK_ROTATION_BACKTEST.md](STOCK_ROTATION_BACKTEST.md)：2016-2026 年
  严格口径下，短期追涨/抄底/经典动量均为负；唯一正收益的「低波动+趋势+择时」
  年化约 0.9%、最大回撤 -33.6%，价值在防守而非盈利。
- 小市值/潜伏因子研究：因子分层、引擎真实撮合参数扫描、逐笔绩效
  （[run_small_cap_backtest.py](scripts/run_small_cap_backtest.py) 等）。
- 三重防未来数据独立审计：[audit_lookahead.py](scripts/audit_lookahead.py)
  （时序错位 / 成交价 / 未来数据特征）。

### 四、既有策略资产

- 国内期货趋势+基差策略（[FUTURES_STRATEGY_DESIGN.md](FUTURES_STRATEGY_DESIGN.md)）：
  统一 T+1 收盘成交口径后，夏普 2.52、月度胜率 70%、最大回撤 -10%。
- qlib 机器学习实验（XGBoost/LightGBM 等 + Alpha158/360）：指出其成分股快照
  带来的幸存者偏差问题，结果不直接用于小资金决策。

### 五、工程

- 顶层 `.gitignore`：排除行情/财务数据、`.venv`、`node_modules`、mlruns、
  密钥（secrets.json）与大体量回测产物。
- vendored 项目统一收纳到 `external/`，保留仓库根的早期练习代码与文档。
- GitHub 仓库：https://github.com/zzlzzlzzl15/quantatitve-trading

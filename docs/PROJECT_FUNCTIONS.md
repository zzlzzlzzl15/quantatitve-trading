# 项目功能文档

> 版本：v1.1.1（2026-12-04）
> 本文回答「**每个模块做什么、怎么用、输出什么**」。
> 需求背景见 [需求文档](PROJECT_REQUIREMENTS.md)，代码结构见 [架构文档](PROJECT_ARCHITECTURE.md)。

---

## 0. 功能全景

```
数据层          分析层              检验层              展示层
──────         ──────             ──────             ──────
日线采集   →   大盘状态机    →    事件研究      →    TSP 面板
板块指数       形态引擎            市值中性化          形态扫描页
板块成分       三层选股            walk-forward       策略对比页
财务数据       形态分数            bootstrap          策略库
                                  ML 对照
```

---

## 1. 数据层

### 1.1 行情数据

| 功能 | 脚本 | 输出 |
|---|---|---|
| A 股日线采集 | `scripts/fetch_akshare_data.py` | `data/akshare_cn_1d/` |
| 日线同步到 TSP | `scripts/market_adapter/auto_sync_daily.py` | `external/tick-stock-panel/data/kline_daily_enriched/` |
| 复权因子 | `scripts/build_adj_factor.py` | `data/adj_factor/` |
| 指数日线 | `scripts/fetch_index.py` / `fetch_index_update.py` | `kline_index_daily/` |
| 板块指数 | `scripts/fetch_sector_index.py` | `data/sector_index/daily.parquet` |
| 板块成分 | `scripts/fetch_sector_constituents.py` | `data/sector_index/constituents.parquet` |
| 期货 | `scripts/fetch_futures_data.py` / `build_futures_panel.py` | `data/futures_cn_1d/` |
| 财务 | `scripts/fetch_financials_to_tsp.py` | `financials/` |
| 每日更新 | `scripts/update_market_data.py` | launchd 16:30 / 09:20 |

**数据规模**：

| 数据 | 规模 | 区间 |
|---|---|---|
| 个股日线（enriched） | 14.6M 行 / 5,868 只 / 4,107 分区 | 2010-01-04 起 |
| 板块指数 | 813,950 行 / 710 板块 | 2021-12-06 起 |
| 板块成分 | 81,072 条 / 5,586 只 | — |
| 指数日线 | 34 MB | 2005 年起 |

### 1.2 数据质量检查

| 脚本 | 作用 |
|---|---|
| `scripts/check_data_integrity.py` | 完整性检查 |
| `scripts/check_daily_quality.py` | 每日数据质量 |
| `scripts/check_suspension_gap.py` | 停牌缺口 |
| `scripts/check_lookahead.py` | **未来数据审计** |
| `scripts/audit_lookahead.py` | 未来数据审计 |
| `scripts/analyze_survivorship.py` | 幸存者偏差 |

---

## 2. 分析层

### 2.1 大盘状态机

**脚本**：`scripts/market_regime.py`
**输出**：`reports/market_regime/regime_daily.csv`

**输入**：上证指数、深证成指、创业板指三者的日线

**逻辑**：三指数**统一构筑形态突破**才确认（短板原则 —— 任一指数见顶/破位则总仓位先降）

**输出列**：

| 列 | 含义 |
|---|---|
| `date` | 日期 |
| `state` | 状态（7 种，见需求文档 §2.2） |
| `pos_cap` | 仓位上限 |
| `style` | 打法（rally 反弹 / breakout 突破 / 空） |
| `note` | 判定理由 |
| `sh_state` / `sz_state` / `cyb_state` | 三个指数各自的状态 |
| `state_raw` | 未平滑的原始状态 |

**因果性**：状态平滑是**因果**的 —— 升级需连续确认，降级立即生效（见顶/下跌不能等确认）。

```bash
.venv/bin/python scripts/market_regime.py
```

### 2.2 形态引擎

**目录**：`scripts/patterns/`

#### 核心模块

| 模块 | 功能 |
|---|---|
| `pivots.py` | 枢轴点检测。`confirmed_at = pivot_at + right` —— **防未来数据的地基** |
| `geometry.py` | 颈线拟合、对称性、圆弧拟合优度、量能分布、ATR 序列 |
| `detectors/` | 双底/三尊底/头肩/倒头肩/杯状带柄/潜伏底/圆弧底/突破 |
| `breakout.py` | 颈线突破检测，minor/major/grand 三级独立枢轴窗口（2/3、3/5、5/8） |
| `registry.py` | 形态注册表 |

#### 尺度自适应（ATR）

- 形态高度一致性：`abs(p1-p2) < 4×ATR`（原为固定百分比）
- 深度判据：`>= 0.5×ATR`

**为什么关键**：固定百分比阈值在不同波动率标的上失真。
接入 ATR 后 **minor 级双底从「无信息」翻转为显著正向**。

#### 形态事件输出

| 事件表 | 行数 | 说明 |
|---|---|---|
| `reports/pattern_events/sector_breakouts.parquet` | 22,382 | 板块层 |
| `reports/pattern_events/stock_breakouts.parquet` | 237,716 | 个股层 / 5,577 只 |

列：`symbol, pattern, direction, scale, formed_date, breakout_date, wait_days,
neckline, breakout_price, height, height_pct, target, volume_ratio,
volume_confirmed, formed_quality`

```bash
# 全市场扫描（分片并行）
.venv/bin/python scripts/patterns/backtest_breakouts.py --scope sector
.venv/bin/python scripts/patterns/backtest_breakouts.py --scope stock
```

### 2.3 形态分数

**模块**：`scripts/patterns/shape_score.py`

**分数定义**：

```
形态分数 = mean(formed_quality, volume_ratio, height_pct, volume_confirmed
               的**当日横截面分位**) × 100
```

用分位而非原始值：颈线高度 %、量比的绝对水平随市场状态漂移（牛市里所有形态都"高"）。
转成"今天这个形态在今天所有形态里排第几"后跨期可比。

**⚠️ 横截面分位必须在全部事件上算**，不能只在白名单子集或导出窗口内算 ——
否则分数含义会随筛选漂移。

**产出**：`shape_score`（0~100）、`score_bucket`（1~5）

**用途**：等风险仓位（`权重 ∝ 1/预测波动率`）。**分数预测波动率，不预测方向。**

### 2.4 三层选股

**脚本**：`scripts/patterns/e2e_backtest.py`

```
第1层  大盘状态机  →  总仓位上限 + 打法
第2层  板块筛选    →  形态信号加权 + 动量排序 → Top 3 板块
第3层  个股精选    →  每板块 Top 2（按 20 日动量）→ 最多 5 个持仓
```

**模式**：

| 模式 | 含义 |
|---|---|
| `momentum` | **纯基线**，完全不碰形态信号（两层都不用） |
| `pattern` | 只买有形态买点信号的板块（无信号不开仓） |
| `hybrid` | 形态信号加权 + 动量排序 |

**关键参数**：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode` | hybrid | momentum / pattern / hybrid |
| `--stop-loss` | None | 止损，稳健平台 -12%~-15%，推荐 -0.13 |
| `--position-sizing` | equal | `shape_risk` = 按形态分数做等风险配置 |
| `--scorecard-json` | None | walk-forward 白名单（诚实口径） |
| `--regime-filter-json` | None | 逐年状态白名单（默认关） |
| `--no-stock-avoid` | False | 关掉个股双顶回避 |

```bash
# 诚实口径
.venv/bin/python scripts/patterns/e2e_backtest.py --start 2022-06-01 --stop-loss -0.13 \
    --scorecard-json reports/pattern_events/yearly_whitelists.json

# 形态分数等风险仓位
.venv/bin/python scripts/patterns/e2e_backtest.py --start 2022-06-01 --stop-loss -0.13 \
    --position-sizing shape_risk --scorecard-json reports/pattern_events/yearly_whitelists.json
```

---

## 3. 检验层

### 3.1 市值中性化基准

**脚本**：`scripts/patterns/size_neutral.py`

**流通股本反推**（`instruments` 表的 `float_shares` 全空）：

```
turnover_rate = volume × 100 / float_shares × 100%
⟹ float_shares = volume × 10000 / turnover_rate     (volume 单位是"手")
```

**实测校验**（2026-12-03）：

| 标的 | 反推 | 实际 |
|---|---:|---:|
| 工商银行 | 2696.1 亿股 | 2694 |
| 贵州茅台 | 12.50 亿股 | 12.56 |
| 宁德时代 | 42.61 亿股 | 44 |
| 平安银行 | 194.06 亿股 | 194 |

**历史市值** = 当前流通股本 × 历史收盘价，按交易日分 10 个规模组。
事件只跟**同规模组等权**基准比。

⚠️ 局限：用当前股本回溯历史会低估历史上股本更小的股票；对**分组排序**影响有限，绝对市值偏大。

```bash
.venv/bin/python scripts/patterns/size_neutral.py --scope sector --horizons 10,20
.venv/bin/python scripts/patterns/size_neutral.py --scope stock  --horizons 10,20
```

### 3.2 事件研究

**脚本**：`scripts/patterns/validate_pattern_scale.py`（板块）、`validate_pattern_scale_stock.py`（个股）

**口径**：
- `ex = fwd_H - bench_H`（超额收益）
- `t = mean(ex) / (std(ex)/√n)`
- 持有期 5/10/20/40 日
- 成本 0.31%（佣金万2.5 双边 + 印花税 0.05% + 滑点 10bp 双边）
- 买入 T+1 开盘：`fwd_h = close.shift(-(h+1)) / next_open × (1-FEE) - 1`

### 3.3 评分卡

| 文件 | 层级 | 内容 |
|---|---|---|
| `scripts/patterns/signal_scorecard.py` | 板块 | `VALID_BUY_SIGNALS`（3 个）、`AVOID_SIGNALS`（5 个）、`INVALID_SIGNALS` |
| `scripts/patterns/stock_signal_scorecard.py` | 个股 | `STOCK_AVOID_SIGNALS`（2 个）、**无买点** |

**前端一致性测试**：`scripts/patterns/tests/test_scorecard_frontend_sync.py`
断言前端白名单与 Python 完全一致。

### 3.4 选择偏误检验

| 脚本 | 作用 |
|---|---|
| `walkforward_scorecard.py` | 白名单的 walk-forward 验证 |
| `scorecard_robustness.py` | 逐年矩阵 + Bonferroni + **Bootstrap 选择偏误** |
| `pattern_t_by_year.py` | 逐年 t 值矩阵 + 符号稳定性 |
| `shape_score_probe.py` | 分数 vs 收益 / vs 波动率的 IC 探查 |
| `score_walkforward.py` | 分数的 walk-forward 选分检验 |

**Bootstrap 的关键发现**：随机抽 5 个顶部形态也能得到 t≈-5.7 ——
「顶部突破后跑输」是**普遍效应**，不是形态选择的功劳。

### 3.5 状态条件化

**脚本**：`scripts/patterns/regime_conditional.py`

分析形态超额收益是否依赖大盘状态。产出 `reports/pattern_events/yearly_regime_whitelist.json`
（逐年状态白名单，供 e2e 的 `--regime-filter-json` 用）。

### 3.6 机器学习对照

| 脚本 | 作用 |
|---|---|
| `ml_shape_model.py` | LightGBM walk-forward 实验 |
| `ml_shape_model_audit.py` | **逐位一致性审计**（独立 pandas 实现 + 突破日截断） |

**结论**：训练内 IC 0.77~0.89 → 样本外 IC **0.014**；审计 60/60 通过 → **无泄漏**。

### 3.7 测试

```bash
.venv/bin/python -m pytest scripts/patterns/tests/ -q     # 47 passed
```

---

## 4. 展示层（TSP 面板）

### 4.1 服务

| 服务 | 端口 | 说明 |
|---|---|---|
| TSP 后端 | 3018 | FastAPI + DuckDB |
| TSP 前端 | 3011 | React + Vite（开发模式，HMR） |
| 行情适配器 | 3021 | 免费行情源 |

### 4.2 页面

| 页面 | 路径 | 数据源 | 功能 |
|---|---|---|---|
| 形态扫描 | `/pattern-scan` | `ext_pattern_scan` | 颈线放量突破列表，**默认只显示已验证信号**，含形态分数/风险权重列 |
| 策略对比 | `/strategy-compare` | `ext_strategy_nav` + `ext_strategy_metrics` | 全部策略的净值曲线 + 指标，共同区间/各自区间切换 |
| 策略库 | 内置 | 策略引擎 | 30 个策略，可搜索（标签 `形态/突破/板块/颈线`） |

### 4.3 ext-data 表

| 表 | 行数 | 生成脚本 |
|---|---:|---|
| `ext_pattern_scan` | 616 | `scripts/patterns/export_to_tsp_extdata.py --scope sector` |
| `ext_strategy_nav` | 18,060 | `scripts/export_strategy_compare.py` |
| `ext_strategy_metrics` | 30 | 同上 |
| `ext_gn_ths` / `ext_hy_ths` | — | 概念/行业 |

**ext-data API 限制**：`/rows` 单次上限 **20,000 行**，支持 `filter`/`sort`/`offset`/`columns`。

### 4.4 策略部署

```bash
bash scripts/deploy_strategies.sh              # 同步 + 热重载 + 校验注册表
bash scripts/deploy_strategies.sh --no-reload  # 只同步
```

**为什么需要**：TSP 刻意把 `data/**` 整个 gitignore（防止 `git pull` 覆盖本地数据），
所以 `data/strategies/custom/*.py` 全部不入库。策略**源头**在 `strategies/`。

---

## 5. 常用命令速查

```bash
# ── 数据 ──
.venv/bin/python scripts/update_market_data.py
.venv/bin/python scripts/fetch_sector_index.py

# ── 状态机 ──
.venv/bin/python scripts/market_regime.py

# ── 形态 ──
.venv/bin/python scripts/patterns/backtest_breakouts.py --scope sector
.venv/bin/python scripts/patterns/size_neutral.py --scope sector
.venv/bin/python scripts/patterns/scorecard_robustness.py

# ── 回测 ──
.venv/bin/python scripts/patterns/e2e_backtest.py --start 2022-06-01 --stop-loss -0.13

# ── 导出到面板 ──
.venv/bin/python scripts/patterns/export_to_tsp_extdata.py --scope sector
.venv/bin/python scripts/export_strategy_compare.py
.venv/bin/python scripts/patterns/export_sector_signal.py
bash scripts/deploy_strategies.sh

# ── 测试 ──
.venv/bin/python -m pytest scripts/patterns/tests/ -q
cd external/tick-stock-panel/frontend && npx vitest run src/custom/strategy-compare/Page.test.tsx

# ── 推送 ──
bash scripts/push_to_github.sh --tag v1.1.1
```

---

## 6. 相关文档

- [需求文档](PROJECT_REQUIREMENTS.md)
- [架构文档](PROJECT_ARCHITECTURE.md)
- [板块形态突破策略文档](STRATEGY_SECTOR_PATTERN_BREAKOUT.md)

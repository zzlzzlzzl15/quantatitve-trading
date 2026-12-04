# 项目架构文档

> 版本：v1.1.1（2026-12-04）
> 本文回答「**代码怎么组织、数据怎么流、怎么部署**」。
> 需求背景见 [需求文档](PROJECT_REQUIREMENTS.md)，模块用法见 [功能文档](PROJECT_FUNCTIONS.md)。

---

## 0. 架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                         外部数据源                                    │
│        akshare / 免费行情 / 同花顺板块 / 财务                         │
└──────────────┬──────────────────────────────────────┬───────────────┘
               │ scripts/fetch_*.py                    │ market_adapter (3021)
               ▼                                      ▼
┌──────────────────────────────┐      ┌───────────────────────────────┐
│   量化仓库 data/              │      │  TSP data/ (vendored)          │
│   ├ sector_index/  21 MB     │      │   ├ kline_daily_enriched 698MB │
│   ├ akshare_cn_1d/ 1.6 GB    │      │   ├ kline_index_daily    34MB  │
│   └ futures_cn_1d/  174 MB   │      │   ├ financials           85MB  │
└──────────────┬───────────────┘      │   ├ ext_data/                  │
               │                      │   └ strategies/custom/         │
               │                      └───────────┬───────────────────┘
               ▼                                  │
┌─────────────────────────────────────┐           │
│         分析层 scripts/              │           │
│  market_regime.py  → 状态机          │           │
│  patterns/ (34 个模块) → 形态引擎     │           │
│  patterns/e2e_backtest.py → 三层回测 │           │
└──────────────┬──────────────────────┘           │
               │ reports/                          │
               ▼                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      TSP 面板 (3018 后端 / 3011 前端)                 │
│   /pattern-scan  ·  /strategy-compare  ·  策略库                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 1. 目录结构

```
量化交易/
├── scripts/                    # 73 个顶层脚本 + patterns/ 34 个
│   ├── fetch_*.py (8)          # 数据采集
│   ├── build_*.py (3)          # 数据构建
│   ├── check_*.py / audit_*.py # 质量与未来数据审计
│   ├── market_regime.py        # 大盘状态机
│   ├── market_adapter/         # 免费行情适配器 (3021)
│   ├── patterns/               # 形态引擎与检验体系 ★
│   │   ├── pivots.py           #   枢轴点（防未来数据地基）
│   │   ├── geometry.py         #   颈线/对称性/ATR
│   │   ├── breakout.py         #   颈线突破
│   │   ├── detectors/          #   各形态检测器
│   │   ├── signal_scorecard.py #   板块层评分卡
│   │   ├── stock_signal_scorecard.py
│   │   ├── shape_score.py      #   形态分数 + 等风险仓位
│   │   ├── size_neutral.py     #   市值中性化基准
│   │   ├── e2e_backtest.py     #   三层端到端回测
│   │   ├── walkforward_scorecard.py / scorecard_robustness.py
│   │   ├── regime_conditional.py
│   │   ├── ml_shape_model.py / ml_shape_model_audit.py
│   │   ├── wave_zscore.py      #   abu 借鉴
│   │   ├── export_to_tsp_extdata.py
│   │   ├── export_sector_signal.py
│   │   └── tests/              #   47 个测试
│   ├── export_strategy_compare.py
│   ├── deploy_strategies.sh    # 策略部署
│   └── push_to_github.sh       # 推送（绕过 DNS 污染）
├── strategies/                 # 策略源码（唯一入库位置）★
│   └── sector_pattern_breakout.py
├── data/                       # 量化仓库自有数据
│   ├── sector_index/           #   板块指数/成分/目录
│   ├── akshare_cn_1d/          #   原始日线
│   └── futures_cn_1d/
├── reports/                    # 分析产物
│   ├── pattern_events/         #   形态事件与检验结果
│   ├── market_regime/          #   regime_daily.csv
│   └── stock_rotation/         #   轮动策略
├── docs/                       # 15 份文档
├── external/
│   ├── tick-stock-panel/       # vendored TSP ★
│   └── refs/                   # GPL 参考项目（gitignored，只读）
├── mlruns/                     # qlib 实验产物
└── workflows/
```

---

## 2. 核心模块设计

### 2.1 形态引擎：防未来数据的地基

```
K 线序列
   │
   ├─ 枢轴点检测 (pivots.py)
   │     pivot_at      = 枢轴实际位置（形态几何位置）
   │     confirmed_at  = pivot_at + right  ← 最早可知位置
   │     ⚠️ 识别日必须用 confirmed_at
   │
   ├─ 几何 (geometry.py)
   │     颈线拟合 / 对称性 / 圆弧拟合优度 / ATR
   │
   ├─ 形态检测 (detectors/)
   │     双底 / 三尊底 / 头肩 / 倒头肩 / 杯状带柄 / 潜伏底 / 圆弧底
   │     三级规模 minor/major/grand → 独立枢轴窗口 (2/3, 3/5, 5/8)
   │
   └─ 突破检测 (breakout.py)
         颈线 + 放量确认 → breakout_date
         ⚠️ breakout_date 收盘才可知 → T+1 开盘成交
```

**关键设计**：`confirmed_at = pivot_at + right` 的确认滞后。
这是全链路无未来数据的根基 —— 枢轴发生在第 t 根，但要等第 t+right 根才能确认。

**尺度自适应（ATR）**：

| 判据 | 固定百分比（旧） | ATR 自适应（新） |
|---|---|---|
| 形态高度一致性 | `abs(p1-p2) < X%` | `abs(p1-p2) < 4×ATR` |
| 深度 | `>= Y%` | `>= 0.5×ATR` |

接入 ATR 后 **minor 级双底从「无信息」翻转为显著正向**（t=+3.13）——
说明此前「双底无效」的结论部分源于固定阈值在不同波动率标的上失真。

### 2.2 三层回测引擎

**脚本**：`scripts/patterns/e2e_backtest.py`

```
trading_days 循环
  │
  ├─ 1. 持仓管理：止损 / 到期（用当日 high/low/close）
  │
  ├─ 2. 大盘状态 → 仓位上限 + 打法
  │      state = regime_map[day]（回溯最多 8 天容忍非交易日缺口）
  │      cap, play = PLAYBOOK[state]
  │
  ├─ 3. 选股（仅在需要加仓且有打法时）
  │      ├─ 形态信号（近 PATTERN_SIGNAL_TTL 交易日）
  │      ├─ ⚠️ sectors_asof = sectors.filter(date <= day)  ← 防未来函数
  │      ├─ compute_sector_scores_day() → Top 3 板块
  │      └─ 每板块按 20 日动量选 Top 2
  │
  ├─ 4. T+1 开盘买入
  │      slot / per_value / 等风险权重
  │
  └─ 5. 净值（按当日收盘盯市）
```

**PLAYBOOK**（状态 → 仓位上限 + 打法）：

| 状态 | 仓位上限 | 打法 |
|---|---:|---|
| S1 下跌中 | 0% | 不交易 |
| S2 缩量见底 | 30% | rally |
| S3 准备反弹 | 50% | rally |
| S4 形态突破 | 40% | breakout |
| S5 趋势中 | 40% | breakout |
| S6a 顶部预警 | 30% | 不交易 |
| S6 见顶趋势结束 | 20% | 不交易 |

**三种模式的隔离**：`use_pattern = args.mode in ("pattern","hybrid")`
同时门控买点加权与回避集合 —— `momentum` 是**纯基线**，两层形态信号都不用，
这样测出的差值才是形态信号的净贡献。

### 2.3 市值中性化

```
个股日线 (14.6M 行)
   │
   ├─ 流通股本反推
   │     float_shares = volume × 10000 / turnover_rate
   │     ⚠️ volume 单位是"手"
   │     ⚠️ turnover_rate 只有 2026 年有值 → 用最新完整交易日反推
   │
   ├─ 历史市值 = 当前流通股本 × 历史收盘价
   │
   └─ 按交易日分 10 个规模组
         size_bucket = ceil(rank(mcap)/len × 10)

基准 = 同 (日期, 规模组) 的等权收益
```

**为什么需要**：形态事件可能偏向小盘股；若不控制规模，
t 值可能只是市值因子的暴露，不是形态 alpha。

### 2.4 形态分数与等风险仓位

```
形态事件 (全部 22,382 条)
   │
   ├─ 四个几何特征 → 当日横截面分位
   │     formed_quality / volume_ratio / height_pct / volume_confirmed
   │     ⚠️ 必须在**全部**事件上算，不能在子集上算
   │
   ├─ shape_score = 分位均值 × 100  (0~100)
   │
   └─ 分数分位桶 (1~5) → 未来波动率映射表
         ⚠️ 映射表按年滚动拟合，拟合窗口严格早于应用窗口
         权重 ∝ 1/预测波动率，截断到 [0.5, 2.0] 倍基准
```

---

## 3. 数据流

### 3.1 每日批处理（launchd 定时）

| 任务 | 时间 | 脚本 | 输出 |
|---|---|---|---|
| `com.zzl.market-data-update` | 16:30 / 09:20 | `scripts/update_market_data.py` | `data/akshare_cn_1d/` |
| `com.zzl.tsp-daily-sync` | 15:45 / 20:00 | `scripts/market_adapter/auto_sync_daily.py` | TSP `kline_daily_enriched/` |
| `com.zzl.market-adapter` | 常驻 | `scripts/market_adapter/server.py` | 127.0.0.1:3021 |

### 3.2 分析流水线（手动触发）

```
1. scripts/market_regime.py
      → reports/market_regime/regime_daily.csv

2. scripts/patterns/backtest_breakouts.py --scope sector
      → reports/pattern_events/sector_breakouts.parquet (22,382 行)

3. scripts/patterns/size_neutral.py --scope sector
      → reports/pattern_events/sector_size_neutral.parquet

4. scripts/patterns/scorecard_robustness.py
      → reports/pattern_events/yearly_whitelists.json

5. scripts/patterns/e2e_backtest.py --scorecard-json ...
      → reports/pattern_events/*.parquet (NAV + yearly)

6. scripts/export_strategy_compare.py
      → TSP ext_data/ext_strategy_nav + ext_strategy_metrics

7. scripts/patterns/export_sector_signal.py
      → TSP data/sector_pattern_signal + sector_constituents

8. scripts/deploy_strategies.sh
      → TSP data/strategies/custom/ + POST /api/strategies/reload
```

---

## 4. TSP 集成

### 4.1 vendored 项目

`external/tick-stock-panel/` 是 vendored 的第三方项目，**有自己的 AGENTS.md 和 CONTRIBUTING.md**。

**必须遵守的约束**：

| 约束 | 说明 |
|---|---|
| 改代码前读 `CONTRIBUTING.md` + `docs/secondary-development.md` | 868 + 534 行 |
| 保持改动最小 | 不重构/重命名/格式化无关代码 |
| 不覆盖工作区已有修改 | |
| 用实际验证结果作为完成标准 | 「代码写完」「页面能开」不算完成 |
| `data/**` 整体 gitignore | **策略文件全部不入库** |

### 4.2 策略库契约

**策略文件**：`data/strategies/custom/<id>.py`（**不入库**，源头在 `strategies/`）

```python
META = {
    "id": "...", "name": "...", "description": "...",
    "tags": [...], "asset_types": ["stock"], "timeframes": ["1d"],
    "params": [{"id","label","type","default","min","max","step"}],
    "scoring": {"momentum_20d": 0.6, "vol_ratio_5d": 0.4},
    "order_by": "score", "descending": True, "limit": 100,
}
EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = ["signal_..."]
EXIT_SIGNALS  = ["signal_..."]
STOP_LOSS = -0.13
MAX_HOLD_DAYS = 10

class XxxMatrixStrategy:
    def required_fields(self) -> frozenset[str]: ...
    def required_warmup_bars(self, params: dict) -> int: ...
    def compute_signals(self, market: MarketDataMatrix, params: dict) -> SignalMatrix: ...

MATRIX_STRATEGY = XxxMatrixStrategy()
```

**矩阵契约**：

| 项 | 说明 |
|---|---|
| `MarketDataMatrix` | time × symbol 的 2D numpy 面板 |
| 核心字段 | `open/high/low/close/volume/tradable/limit_up_locked/limit_down_locked` |
| 扩展字段 | `fields: Mapping[str, np.ndarray]` |
| `matrix_feature(market, name)` | 惰性计算；先查 `fields` → 因子注册表 → `_MATRIX_COMPUTED_FEATURES` |
| **未知特征名** | **抛 `ValueError: unsupported matrix feature`** |
| T+1 成交 | **引擎统一处理，策略层不做 shift** |
| fail-closed | 数据缺失 → 该位置填 0，不抛异常 |

**⚠️ `research_only: true` 会让策略在策略库里不可见**
（`/api/strategies/{id}` 返回 404，筛选器也跳过）—— 与「让策略可搜到」的需求相反。

**热重载**：`POST /api/strategies/reload`（原子替换，任一策略失败则保留上一版）

### 4.3 ext-data 契约

**目录**：`data/ext_data/<name>/{config.json, part.parquet}`

**API**：

| 端点 | 说明 |
|---|---|
| `GET /api/ext-data/{id}/rows` | `limit` **上限 20,000**、`offset`、`filter`（`字段:值1\|值2`）、`sort`、`columns`、`start_date`/`end_date` |
| `GET /api/ext-data/{id}/dimension-members` | 维度成员 |

**前端 helper** `api.extDataRows(id, {date, limit, columns})` **不支持** `filter`/`offset` ——
所以数据集要控制在 20,000 行内，否则需要直接 fetch 分页。

### 4.4 自定义页面

```
frontend/src/custom/<namespace>/
├── extension.tsx    # 注册清单（路由 + 导航）
├── Page.tsx         # 页面实现（React.lazy 按需加载）
└── Page.test.tsx    # vitest 测试
```

构建时自动发现挂载，**无需修改核心路由和导航文件**。
冲突（路由/ID 撞车）由扩展注册表启动时检测，冲突的扩展整体拒绝。

**ECharts 用法**：`import * as echarts from 'echarts'` + 自定义 `useEChart` hook
（惰性 init + ResizeObserver + `notMerge` setOption）。
测试时 jsdom 无 canvas，需 `vi.mock('echarts', ...)`。

---

## 5. 部署与运维

### 5.1 服务

| 服务 | 端口 | 启动方式 | 日志 |
|---|---|---|---|
| TSP 后端 | 3018 | launchd / nohup uvicorn | `/tmp/tsp_backend.log` |
| TSP 前端 | 3011 | `npx vite --host 0.0.0.0 --port 3011` | `/tmp/tsp_frontend.log` |
| 行情适配器 | 3021 | launchd `com.zzl.market-adapter` | `logs/market_adapter.launchd.log` |

**后端 PYTHONPATH**（必须）：

```bash
PYTHONPATH=".:../packages/tivelo-data/src:../packages/tivelo-contracts/src:../packages/tivelo-market-cn/src:../packages/tivelo-extensions/src:../packages/tivelo-backtest/src"
```

**Python 环境**：
- 量化仓库：`.venv/bin/python`（lightgbm/xgboost/catboost/torch/sklearn/mlflow/qlib）
- TSP 后端：`external/tick-stock-panel/backend/.venv/bin/python`

### 5.2 Git

| 项 | 值 |
|---|---|
| 远端 | `https://github.com/zzlzzlzzl15/quantatitve-trading.git` |
| 推送 | `bash scripts/push_to_github.sh [--tag vX.Y.Z]` |
| DNS 绕过 | `git -c http.curloptResolve="github.com:443:140.82.112.3"` |

**DNS 污染**：本机 DNS 把 github.com 解析到 57.155.223.240（不通），
`push_to_github.sh` 依次试候选 IP（140.82.112.3 / 140.82.114.3 / 20.205.243.168 / 20.27.177.116）。

### 5.3 gitignore 要点

| 路径 | 原因 |
|---|---|
| `external/tick-stock-panel/data/` | TSP 刻意设计：防 git pull 影响本地数据 |
| `external/refs/` | GPL 参考项目，只读不抄 |
| `data/akshare_cn_1d/` `futures_cn_1d/` | 大体量行情 |
| `reports/pattern_events/*.parquet` | 可重新生成的产物 |
| `data/user_data/secrets.json` | 密钥 |

---

## 6. 技术栈

| 层 | 技术 |
|---|---|
| 数据处理 | Polars（v2 API）、DuckDB、PyArrow |
| 后端 | FastAPI、Pydantic v2 |
| 前端 | React 18、TypeScript、Vite、TanStack Query、Tailwind、ECharts |
| 机器学习 | lightgbm 4.7 / xgboost 3.2 / catboost 1.2.10 / torch 2.15 / sklearn 1.9.1 / mlflow 3.0.18 / qlib 0.9.7 |
| 测试 | pytest（47）、vitest（11） |
| 调度 | launchd |

### 6.1 Polars v2 API 陷阱（本项目踩过的）

| 陷阱 | 正确写法 |
|---|---|
| `group_by()` 迭代产出**元组/列表键** | `key[0] if isinstance(key, (list, tuple)) else key` |
| `bool(DataFrame)` 抛 TypeError | `df is None or df.height == 0` |
| `rolling_std(10, 10)` 位置参数错误 | `rolling_std(window_size=10)` |
| `concat_list(...).mean()` 不支持 | `.list.mean()` |
| `qcut` 已移除 | `bin_quantiles` |
| 正在写入的 parquet 分区会 panic | 排除最新分区（`_partition_files()`） |

---

## 7. 已知技术债

| 项 | 影响 | 计划 |
|---|---|---|
| 动量层亏损未排查 | -15.00% vs 基准 +13.96% | **优先级最高** |
| 板块形态突破策略未回测 | 等引擎 4 个惰性特征落地 | 进行中 |
| 板块数据只到 2021-12 | 样本仅 4.5 年 | 数据源限制 |
| qlib ML 曲线未审计 | 可能含未来数据 | 面板已标注 |
| `sector_breakouts.parquet` 与 HEAD 不同步 | 22,382 vs 23,487 行 | 待确认是否正常管道刷新 |
| 策略文件不入库 | 29 个 TSP 自带策略无版本控制 | 已建 `strategies/` + 部署脚本（本仓库的已解决） |

---

## 8. 相关文档

- [需求文档](PROJECT_REQUIREMENTS.md)
- [功能文档](PROJECT_FUNCTIONS.md)
- [板块形态突破策略文档](STRATEGY_SECTOR_PATTERN_BREAKOUT.md)
- [形态分数与仓位控制](SHAPE_SCORE_POSITION_SIZING.md)
- [状态条件化分析](REGIME_CONDITIONAL_ANALYSIS.md)

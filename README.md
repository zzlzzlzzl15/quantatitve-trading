# quantatitve-trading

个人 A 股 / 国内商品期货**量化研究与交易工作台**。围绕「本地免费数据 → 面板集成 →
策略研究 → 严格无未来函数回测」的完整闭环构建，面向 **10 万元级小资金**的真实可执行性。

> 当前版本：**v1.1.0**（2026-12-03），更新内容见 [CHANGELOG.md](CHANGELOG.md)。

---

## 这是什么

一个本地化的量化研究环境，包含五部分：

1. **数据底座**：全历史全 A 日线（含退市股，防幸存者偏差）、财务三表+指标、除权因子、
   期货主力连续数据；通过免费接口 + 官方数据源落盘，不依赖昂贵的数据订阅。
2. **行情面板**：集成 [Tick Stock Panel](external/tick-stock-panel/)（TSP），提供
   K线、实时行情、五档盘口、分钟数据、异动监控、概念板块、回测与策略管理。
3. **免费行情适配**：用新浪/腾讯免费行情为面板补齐实时、五档、分钟、全量分钟四项盘中数据，
   零 API Key，开机自启。
4. **形态引擎 v2**：日本蜡烛图经典形态（双底/三尊底/头肩/杯状带柄/潜伏底/圆弧底）识别 →
   颈线放量突破 → 事件研究 → **按 (形态 × 级别) 裁定**；可直接在面板内「形态扫描」页查看。
5. **策略研究与回测**：期货趋势/基差策略、qlib 机器学习实验、A 股截面轮动与小市值研究，
   全部经过统一的成交口径与防未来函数审计。

## 目录结构

```
quantatitve-trading/
├── external/
│   ├── tick-stock-panel/   # TSP 行情/回测面板 (vendored, 含本地数据与自定义源配置)
│   └── QuantMind/          # QuantMind 桌面量化平台 (vendored)
├── scripts/
│   ├── patterns/           # 形态引擎 v2: 枢轴/几何/检测器/突破/事件检验/评分卡
│   ├── market_adapter/     # 免费行情 HTTP 适配服务 + launchd 自启 + 日K自动同步
│   ├── market_regime.py    # 大盘三指数共振状态机 (S1-S6)
│   ├── stock_rotation_backtest.py   # A股严格无未来函数回测引擎
│   ├── fetch_akshare_data.py        # akshare 全历史日线采集
│   ├── import_akshare_to_tsp.py     # 导入 TSP parquet
│   ├── fetch_financials_to_tsp.py   # 东财财务数据采集
│   ├── build_adj_factor.py          # 前复权因子反推除权事件
│   ├── futures_*.py                 # 国内期货策略回测/稳定性/稳健性
│   ├── run_small_cap_backtest.py    # 小资金策略引擎回测
│   └── audit_lookahead.py           # 防未来数据三重审计
├── workflows/              # qlib 训练工作流 (LightGBM/XGBoost/CatBoost/...)
├── data/                   # 本地行情数据 (gitignore, 不入库)
├── reports/                # 回测产物 (大数据部分 gitignore)
├── docs (根目录 *.md)      # 策略设计与审计报告
└── CHANGELOG.md
```

## 核心研究结论（诚实版）

所有结论都来自本仓库脚本的实测，而不是经验之谈：

- **期货**（2010-2026，4100 交易日，67 品种）：趋势族 50% + 基差族 50%、日频、
  10% 波动率目标，统一 T+1 收盘成交口径下，**夏普 2.52、月度胜率 70%、最大回撤 -10%**。
  详见 [FUTURES_STRATEGY_DESIGN.md](FUTURES_STRATEGY_DESIGN.md)。
  注：期货一手保证金数万，10 万本金无法充分分散，小资金不建议直接上。
- **A 股选股轮动**（2016-2026，5870 只含退市）：严格无未来函数、真实成本与涨跌停下，
  短期追涨、抄底反转、经典 12-1 月动量**均为负收益**；唯一正收益的「低波动+趋势+择时」
  年化约 0.9%，价值在熊市防守而非盈利。详见
  [STOCK_ROTATION_BACKTEST.md](STOCK_ROTATION_BACKTEST.md)。
- **幸存者偏差警示**：早期 qlib ML 实验（累计 +989%）使用了**当前指数成分股快照**，
  属于未来数据，不能直接采信；这也是本项目转向全历史含退市股票池的原因。
- **形态突破（板块层，22,987 个颈线突破事件）**：买点必须是**颈线放量突破日**，
  而不是"形态成立日"——后者 alpha 为负。
  **有效性强烈依赖 (形态 × 级别) 组合**，按形态一刀切会全错：
  - 可用：(三尊底, major) 10日超额 +0.59% (t=+4.12)、(双底, minor) +0.42% (t=+3.13)
  - 硬过滤：(三重顶, minor) -1.69% (t=-6.75)、(双顶, grand) -1.14% (t=-6.50)
  - 明确无效：杯状带柄（全部级别，major 20日 t=-4.30）
  - **尺度自适应是关键**：接入 ATR 判据后 (双底, minor) 从"无信息"翻转为显著正向；
    固定百分比阈值在不同波动率标的上失真，检验结论不可信。
  - 详见 [docs/PATTERN_V2_BREAKOUT_VALIDATION.md](docs/PATTERN_V2_BREAKOUT_VALIDATION.md)。
- **三层框架端到端回测（10 万资金，2022-06 ~ 2026-12，1093 交易日）**：
  把「大盘三指数状态机 → 板块形态筛选 → 个股精选」接起来实测。
  ⚠️ **下面这张表用的是含选择偏误的白名单**（从含测试期的全样本挖出），
  不能当样本外成绩看：

  | 打法 | 总收益 | 夏普 | 最大回撤 |
  |---|---:|---:|---:|
  | 纯动量（基线，不用形态） | **-18.94%** | -0.27 | -41.07% |
  | 纯形态（只买已验证信号板块） | +9.74% | 0.24 | -24.02% |
  | **形态 + 动量** | **+21.18%** | **0.45** | **-19.81%** |
  | _同期基准（全市场等权板块）_ | _+13.77%_ | _0.25_ | _-44.72%_ |

  **把白名单放进 walk-forward（每年只用该年之前的数据挖）后**：

  | 打法 | 全样本白名单 | walk-forward 白名单 |
  |---|---:|---:|
  | 纯动量 | -15.00% | -15.00% |
  | **形态 + 动量** | +21.19% | **-9.27%** |
  | 纯形态 | +11.19% | +8.98% |

  → **形态层的方向性 alpha 尚未被证明。** 唯一站得住的是**回避**信号
  （2026 年 walk-forward avoid t=-3.68）。
  - **真正稳定的信号是波动率**：形态分数（四个几何特征的当日横截面分位均值）
    稳定预测未来波动率（top 方向 `height_pct` 逐年 IC 5/5 为正），不预测方向。
    因此用于**等风险仓位**（分数高 → 预测波动大 → 仓位小）。
  - **动量层本身亏损**（-15.00% vs 基准 +13.96%），这是目前最大的问题，尚未排查。
  - 详见 [docs/SHAPE_SCORE_POSITION_SIZING.md](docs/SHAPE_SCORE_POSITION_SIZING.md)、
    [docs/REGIME_CONDITIONAL_ANALYSIS.md](docs/REGIME_CONDITIONAL_ANALYSIS.md)、
    [docs/ML_SHAPE_EXPERIMENT.md](docs/ML_SHAPE_EXPERIMENT.md)。
- **指数层形态**：18 组检验全部 |t|<2.35，且 83% 与既有状态重合 → **负面结论，不接入状态机**。

## 形态引擎 v2 怎么用

```bash
# 1) 板块形态突破回溯 (多级别 + ATR 尺度自适应)
.venv/bin/python scripts/patterns/backtest_breakouts.py --scope sector

# 2) 事件研究: 相对全市场等权基准的超额收益与 t 值
.venv/bin/python scripts/patterns/validate_breakouts.py

# 3) 看裁定后的白名单
.venv/bin/python scripts/patterns/signal_scorecard.py

# 4) 导出到面板, 然后在 TSP 里打开「形态扫描」页
.venv/bin/python scripts/patterns/export_to_tsp_extdata.py
```

面板页面会**逐行标注该 (形态 × 级别) 是否已被统计验证**，并默认只显示已验证信号，
避免拿未检验的形态当决策依据。

## 防未来数据纪律

本项目把「不用未来数据」作为硬约束，关键规则：

- 信号在 T 日收盘后用截至 T 的数据计算，**T+1 开盘/收盘成交**（不吃信号当天 bar）。
- 一字涨停买不进、一字跌停卖不出、停牌不可成交，连续长期停牌按退市核销。
- 涨跌停用**不复权价**判定，收益用前复权价；整手 100 股、佣金+印花税+滑点齐全。
- 股票池用全历史含退市标的，不用当前成分股快照。
- 独立审计脚本三重反查：时序错位、成交价、未来数据特征。

## 数据与环境

- 本地数据目录（`data/`、`external/tick-stock-panel/data/`）与密钥
  （`secrets.json`，含 fuyao Key）均已 gitignore，**不会上传**。
- Python：建议使用各子项目自带 venv；面板后端在 `external/tick-stock-panel/backend/.venv`。
- 免费行情适配与日K自动同步通过 macOS launchd 托管，详见
  [scripts/market_adapter/README.md](scripts/market_adapter/README.md)。

## 快速上手

```bash
# A股严格回测 (首次构建宽表缓存约 3-4 分钟, 之后秒级)
.venv/bin/python scripts/stock_rotation_backtest.py \
  --factor lowvol --hold M --top 20 --use-ma200 --regime --start 2016-01-01

# 期货策略回测
.venv/bin/python scripts/futures_backtest.py --exec-lag 2

# 免费行情服务
external/tick-stock-panel/backend/.venv/bin/python scripts/market_adapter/server.py
```

## 免责声明

本仓库仅为个人量化学习与研究记录，不构成任何投资建议。历史回测不代表未来收益，
市场有风险，交易需谨慎。

---

早期练习代码（`Franz_backtest_system/`、若干 .py / .ipynb / .docx）保留在仓库根目录，
作为学习轨迹留存。

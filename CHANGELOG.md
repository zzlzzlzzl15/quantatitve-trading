# 更新日志 / Changelog

本项目版本号语义：主版本.功能版本.修订号。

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

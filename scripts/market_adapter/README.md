# 免费行情适配服务 (market-adapter)

把新浪财经免费行情（腾讯兜底）包装成 TSP（tick-stock-panel）自定义 HTTP 数据源契约，
无需任何 API Key，提供四项盘中数据：

| 数据集 | 端点 | 来源 | 说明 |
| --- | --- | --- | --- |
| realtime | `GET /realtime` | 新浪批量行情 | 全 A（沪深北）实时快照，60s 服务端缓存 |
| depth5 | `GET /depth5?symbols=` | 新浪行情内嵌五档 | 买卖五档，批量 |
| minute | `GET /minute?symbols=` | 新浪 1m K 线 | 约最近 4 个交易日（免费源历史深度限制） |
| full_minute | `GET /full_minute?symbols=` | 同上，仅当日窗口 | 供全量分钟修复轮盘中落盘 |

单位：价格=元，volume=手（新浪返回股数，服务端 /100），amount=元，
涨跌幅/振幅=小数制（0.0366 表示 3.66%），timestamp=成交时刻 epoch 毫秒（北京时间）。

标的池读取 `external/tick-stock-panel/data/instruments/part.parquet`，
因此必须用面板后端 venv（含 polars）启动：

```bash
external/tick-stock-panel/backend/.venv/bin/python scripts/market_adapter/server.py
```

## 自启动

已安装 launchd 用户服务 `com.zzl.market-adapter`（开机自启 + 崩溃重启）：

```bash
# plist 源文件
scripts/market_adapter/com.zzl.market-adapter.plist
# 安装位置
~/Library/LaunchAgents/com.zzl.market-adapter.plist

launchctl kickstart -k gui/$(id -u)/com.zzl.market-adapter   # 手动重启
launchctl bootout gui/$(id -u)/com.zzl.market-adapter        # 停止
```

日志：`logs/market_adapter.log`（手动启动）或 `logs/market_adapter.launchd*.log`（launchd）。

## 日K 自动同步 (launchd)

面板自身的日K同步是工作日 15:35 的一次性 cron，错过不补、启动时也不补。
`auto_sync_daily.py` + `com.zzl.tsp-daily-sync.plist` 解决这个问题：

- **开机/登录后**：等后端就绪，自动判断日K是否落后，落后就触发盘后管道补缺口
- **工作日 15:45 与 20:00**：各补一次（应对白天关机错过 15:35）
- 数据已最新时脚本立即退出，不做多余操作；面板接口自带单飞去重

```bash
# 手动跑一次
external/tick-stock-panel/backend/.venv/bin/python scripts/market_adapter/auto_sync_daily.py
external/tick-stock-panel/backend/.venv/bin/python scripts/market_adapter/auto_sync_daily.py --force
launchctl kickstart -k gui/$(id -u)/com.zzl.tsp-daily-sync   # 立即触发 launchd 任务
```

日志：`logs/tsp_daily_sync.launchd.log`。

## 面板侧配置

- 数据源 YAML：`external/tick-stock-panel/data/data_sources/free_market.yaml`
  （面板启动自动加载；改后在「设置 → 数据源」点重新加载）
- 路由偏好保存在 `data/user_data/preferences.json`：
  realtime / minute / depth5 / full_minute → `free_market`

## 限制

- 新浪分钟 K 仅保留最近约 4 个交易日，不能替代长历史分钟回测数据。
- 收盘后实时服务自然停止轮询；全量分钟落盘仅在 A 股交易时段运行。
- 东财 push2 接口对本机网络间歇性封禁，故未采用；新浪 hq.sinajs.cn 与腾讯 qt.gtimg.cn
  双源互为兜底。

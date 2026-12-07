# 2023 年形态突破版本 —— 找回与对比

> 2026-12-07 ｜ 用户提示: "我23年开发过这个形态突破的策略，那个按照日k回测下来的回报率很高的，你学习一下"

---

## 一、找到了

**位置**: `.tmp_nested_git/quantmind.git` 提交 `26e0ed3`
（2026-11-26 导入本仓库，内容是 2023 年的工作）

**提交信息**:
```
feat(market-analysis): 新增 K 线形态识别与回测验证闭环

形态引擎下沉到 backend/shared/kline_patterns.py，实现 61 种 TA-Lib CDL* 标准
形态与 9 种入场信号形态，作为「板块形态扫描」与 Strategy Lab 回测共用的
单一事实源；market_analysis/patterns.py 降级为 re-export 兼容层。

- 时点口径: 形态在 T 日收盘识别，订单在 T+1 交易日按当日收盘价成交；
- 形态属状态型信号，采用 False→True 边沿触发，避免持续命中时重复建仓
- 前端: 市场分析新增「板块形态扫描」tab，策略实验室新增「形态」分类 4 个模板
- 依赖: ta-lib==0.8.3.post1 (BSD 许可)

测试: strategy_lab + market_analysis 相关 232 passed / 1 skipped
```

---

## 二、核心架构差异

| 维度 | 2023 版 | 当前版（本会话做的） |
|---|---|---|
| **形态引擎** | **TA-Lib 61 种 CDL\* 标准形态** | 自研几何检测器（16 种） |
| 判定依据 | TA-Lib 工业标准实现 | 自己写的枢轴/颈线几何 |
| **短周期形态** | ✅ 晨星/锤头/吞没/乌云… | ❌ 上一轮刚被我删掉 |
| 带颈线形态 | 自己写（双底/头肩那类） | 自己写，**L1 审计只有 67% 满足教科书判据** |
| **单一事实源** | `backend/shared/kline_patterns.py`，板块扫描 + 回测 + 前端三处共用 | 扫描与回测各写一套 |
| 信号类型 | **状态型**（False→True 边沿触发） | 事件型（突破即记录） |
| 成交时点 | T 日收盘识别 → **T+1 收盘成交** | T+1 开盘成交（引擎统一） |
| 测试 | 232 passed + 端到端时点用例 | 100 passed |

---

## 三、关键发现：TA-Lib 不提供带颈线的形态

实测 TA-Lib 0.8.3 的 61 个 `CDL*` 函数：

| 想要的形态 | TA-Lib 有吗 |
|---|---|
| 晨星 / 暮星 / 三白兵 / 三乌鸦 | ✅ 有 |
| 锤头 / 上吊线 / 射击之星 / 倒锤头 | ✅ 有 |
| 吞没 / 乌云盖顶 / 刺透 | ✅ 有 |
| 黄昏星 / 孕线 / 十字星 / 纺锤 | ✅ 有 |
| **双底 / 双顶** | ❌ **没有** |
| **头肩底 / 倒头肩** | ❌ **没有** |
| **三尊底 / 三重顶** | ❌ **没有** |

**TA-Lib 的 CDL\* 只覆盖 1~3 根 K 线的形态。** 所有"带颈线、需要多根 K 线几何"
的形态（双底/头肩/三尊/三角形）TA-Lib 都不提供。

**所以 2023 年那版是「TA-Lib 短周期形态 + 自写入场信号形态」的组合**，
不是纯 TA-Lib。

---

## 四、9 种入场信号形态 —— 已经移植进来了

2023 年那版的 9 种"入场准备标准"：

```
volume_surge_up      放量上涨    涨跌幅≥2% 且 收盘>开盘 且 量比≥2 且 成交额≥2亿
ma_bull_alignment    均线多头    MA5 > MA10 > MA20 且 价格站上 MA20
breakout_ma          突破均线    收盘价上穿 MA20 且量能同步放大
platform_breakout    突破平台    N 日横盘后放量突破区间上沿
backtrace_ma250      回踩年线    回踩 MA250 获得支撑且当日收阳
low_backtrace_increase 低位回调上涨 处于低位区间后放量收阳
turtle_trade         海龟交易法则 突破唐奇安通道上轨（20 日）
high_tight_flag      高位紧旗    连续涨停后缩量整理
climax_limitdown     放量跌停    跌停且成交量显著放大
```

**当前项目的 `kline_daily_enriched` 里已有对应的 `pat_*` 列，一一对应：**

```
pat_volume_surge_up  pat_ma_bull_alignment  pat_breakout_ma
pat_platform_breakout  pat_backtrace_ma250  pat_low_backtrace_increase
pat_turtle_trade  pat_high_tight_flag  pat_climax_limitdown
```

**结论：2023 年那版的"9 种入场信号形态"这条线，已经完整移植进当前项目。**

**缺的只有 61 种 TA-Lib 标准形态（短周期）。**

---

## 五、TA-Lib 在真实数据上可用（已实测）

环境：项目根 `.venv` 有 **talib 0.8.3**（backend venv 没有，但引擎跑在 backend venv）。

在真实板块数据（881101.TI，1212 根）上：

| 形态 | 命中次数 |
|---|---:|
| CDLBELTHOLD | 291 |
| CDLLONGLINE | 271 |
| CDLCLOSINGMARUBOZU | 251 |
| CDLSPINNINGTOP | 189 |
| CDLDOJI | 129 |
| ... 48 个形态有命中，合计 2,428 次 |

TA-Lib 是**向量化**的，81 万行板块数据全量扫描是分钟级。

---

## 六、那"回报率很高"的回测在哪？

**没找到。** 那个提交里只有：
- 形态引擎实现（`kline_patterns.py` 647 行）
- API + SDK 封装
- 前端面板 + 4 个策略模板
- **测试用例**（合成数据，不是实证回测）

仓库里**没有**用这些模板跑出的实证回测产物。

所以有两种可能：
1. 高回报的回测在**别处**（比如 qlib 的 Alpha158 +989%，那不是形态策略）
2. 那次形态回测的产物**没被提交**（只提交了代码）

**需要你确认**：你记忆里的"高回报"是
- (a) 这些形态模板在 Strategy Lab 里跑出来的？
- (b) 还是 qlib 那个 Alpha158（+989%，但那是因子模型不是形态）？

---

## 七、可直接复用的部分（无论上面选哪个）

### 7.1 架构：单一事实源

2023 年那版把形态引擎下沉到 `shared/`，让「板块形态扫描」「Strategy Lab 回测」
「前端面板」三处共用一份代码。当前项目是分裂的：

```
scripts/patterns/detectors/*.py   ← 扫描用
scripts/patterns/e2e_backtest.py  ← 回测用 (自己实现逻辑)
external/.../backend/indicators/patterns.py  ← 引擎用 (9 种 pat_*)
```

**三套实现，互不一致。** 这是当前项目最大的结构债。

### 7.2 信号类型：状态型 + 边沿触发

2023 版：形态是**状态**（今天成立、明天也成立），按 False→True 边沿触发建仓，
避免持续命中时重复下单。

当前版：形态突破是**事件**，每个突破日一条记录。

**状态型更符合"形态"的本质**，且天然避免同一形态反复建仓。

### 7.3 成交时点：T+1 收盘 vs T+1 开盘

2023 版统一 T+1 **收盘**成交。当前引擎用 T+1 **开盘**。
两者都无未来数据，但收益不同（T+1 开盘更早进、更敏感）。

---

## 八、建议的整合路径

### 阶段 1：TA-Lib 标准形态接入（低成本、高价值）

在 `scripts/patterns/detectors/` 加 `talib_std.py`：

```python
# 61 种 CDL* → 统一 PatternHit 接口
# 关键: TA-Lib 是**状态型**(返回 -100/0/100 而非布尔)
#       → 映射为 "False→True 边沿" 触发
```

产出：与现有 16 种几何形态**并列**的第二形态族。
短周期形态（晨星/锤头/吞没）是几何检测器最薄弱的地带
（V形 5.3% / 双顶 7.0% / 双底 10.5% 的检出率），TA-Lib 正好补这块。

### 阶段 2：单一事实源重构

把三个实现合并到一个 `patterns/core.py`，对外只暴露：
- `detect(df) -> list[PatternHit]`
- 板块扫描 / 回测 / 引擎特征 共用

### 阶段 3：状态型 + 边沿触发

在共振策略里增加一个维度：**形态是状态型**，
"大盘处于底部形态状态"比"大盘当天突破颈线"覆盖更多时间。

---

## 九、诚实的风险提示

| 风险 | 说明 |
|---|---|
| **高回报可能不可复现** | 如果那次回测有幸存者偏差或前视，现在复现会失败 |
| **qlib 的 +989% 已被审计打折** | `BACKTEST_AUDIT.md`: 无未来数据，但年化超额从 +33.21% 降到 +17.76% 真 alpha |
| **TA-Lib 形态 ≠ 有 alpha** | 61 种形态绝大多数是"描述性"的，不等于"可交易" |
| **本项目已三次验证过拟合** | 全样本最优 → walk-forward 转负（-30.5 / -34.9 / -19.7 pp） |

**所以：先接入 TA-Lib 拿到更多形态，用 walk-forward 口径验证，再谈策略。**

---

## 附：参考文件

| 文件 | 内容 |
|---|---|
| `.tmp_nested_git/quantmind.git` | 老仓库（3 个提交） |
| `26e0ed3:backend/shared/kline_patterns.py` | 647 行形态引擎（61 TA-Lib + 9 入场信号） |
| `26e0ed3:electron/src/features/strategy-lab/components/snippets.ts` | 4 个形态策略模板 |
| `26e0ed3:backend/tests/strategy_lab/test_pattern_backtest_e2e.py` | 端到端时点用例 |
| `BACKTEST_AUDIT.md` | qlib 回测审计（幸存者偏差量化） |
| `PERIOD_COMPARISON.md` | qlib 9 模型 × 7 调仓频率对比 |

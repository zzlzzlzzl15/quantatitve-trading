# 功能分拆文档 —— 板块形态突破（三层筛选）

> 版本 v1.0 ｜ 2026-12-04
> 配套文档: [需求](REQUIREMENTS.md) ｜ [实现](IMPLEMENTATION.md)

---

## 0. 模块总览

```
                        ┌─────────────────────────┐
                        │   数据层 (只读)          │
                        │  kline_daily_enriched   │
                        │  kline_index_daily      │
                        │  sector_index/daily     │
                        │  instruments            │
                        │  financials/metrics     │
                        └────────────┬────────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        │                            │                            │
┌───────▼────────┐        ┌──────────▼─────────┐      ┌───────────▼─────────┐
│ 形态识别层      │        │ 可信度校准层        │      │ 三层信号层          │
│ scripts/patterns│       │ confidence_         │      │ e2e_backtest.py    │
│ /detectors/     │──────▶│ calibration.py      │─────▶│ + 引擎惰性特征      │
└────────────────┘        └────────────────────┘      └────────────────────┘
        │                                                     │
        │                                                     ▼
        │                                            ┌────────────────────┐
        └───────────────────────────────────────────▶│ 策略层              │
                                                     │ strategies/*.py    │
                                                     │ + TSP 策略库       │
                                                     └────────────────────┘
```

---

## 1. 形态识别层

### 1.1 模块清单

| 文件 | 行数 | 职责 | 形态数 |
|---|---|---|---:|
| `detectors/base.py` | ~120 | `PatternHit` 数据结构、形态键常量、`DIRECTION`/`NAMES` 字典、`quality_components` 字段 | — |
| `detectors/geometry.py` | ~230 | `combine_quality`/`score_similarity`/`score_inverse`/`atr_series`/`line_from_points`/`symmetry_ratio` | — |
| `detectors/double.py` | ~226 | 双底 / 双顶 | 2 |
| `detectors/triple.py` | ~150 | 三尊底 / 三重顶 | 2 |
| `detectors/head_shoulder.py` | ~183 | 头肩底 / 倒头肩 | 2 |
| `detectors/cup_handle.py` | ~155 | 杯状带柄 | 1 |
| `detectors/latent.py` | ~219 | 潜伏底 / 圆弧底 / 圆弧顶 | 3 |
| `detectors/v_reversal.py` | ~211 | V形反转 / 倒V形反转 | 2 |
| `detectors/triangles.py` | — | 上升/下降三角形、上升/下降楔形 | 4 |
| `detectors/breakout.py` | ~170 | 颈线突破检测 (`find_breakout`)、`SCALE_PARAMS`、`BreakoutEvent` | — |
| `detectors/profiles.py` | ~75 | 参数档位 (`default` / `wide`) | — |

**合计 16 种形态。**

### 1.2 统一接口

所有检测器遵循同一签名:

```python
def detect_xxx(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    pivot_lows: list[int],
    pivot_highs: list[int],
    *,
    key: str = <形态键>,
    ...形态专属参数...,
    atr_now: float | None = None,
) -> PatternHit
```

**输出契约** (`PatternHit`):

| 字段 | 类型 | 含义 |
|---|---|---|
| `key` | str | 形态键 |
| `found` | bool | 是否成立 |
| `quality` | float | 几何可信度 0~1 (加权合成) |
| `quality_components` | dict | 分项得分, 如 `{"价差对称": 0.82}` |
| `points` | list[dict] | 构成点 `[{idx, price, role}]`, role 是中文语义标签 |
| `neckline` | float\|None | 颈线价位 (突破基准) |
| `target` | float\|None | 量度目标 (描述用, 不进信号) |
| `scale` | str\|None | minor / major / grand |
| `height` / `height_pct` | float\|None | 形态高度 (绝对/相对) |
| `meta` | dict | 附加判据数据 (供诊断) |

### 1.3 质量分构成

每个形态的 `quality` 由 `combine_quality((分项得分, 权重), ...)` 合成。

| 形态 | 分项 | 权重 |
|---|---|---|
| 双底/双顶 | 价差对称 / 反弹幅度 / 颈线水平 / 形态跨度 | 0.30 / 0.30 / 0.20 / 0.20 |
| V形反转 | 跌幅 / 反弹幅度 / 斜率对称 / 下跌速度 / 急跌特征 | 0.24 / 0.24 / 0.24 / 0.14 / 0.14 |
| 三角形/楔形 | 边线拟合优度 / 收敛度 / 触边数 / 持续时间 | 见实现 |
| 头肩/倒头肩 | 头肩比 / 两肩对称 / 颈线水平 / 跨度 | 见实现 |

**分项分解的价值**: 事后可以研究"哪一分项真正预测成功率", 而不只有一个无法解释的总分。

### 1.4 尺度自适应

固定百分比阈值在不同价位/波动率标的含义完全不同, 导致大量误报。
统一改用 ATR 相对尺度:

| 判据 | 阈值 |
|---|---|
| 两极值点高度差上限 | `< 4×ATR` (wide 档 6×) |
| 形态高度下限 | `≥ 0.5×ATR` (wide 档 0.3×) |
| 颈线相对斜率上限 | `0.012` (wide 档 0.020) |

### 1.5 级别判定

`SCALE_PARAMS` 用**不同的枢轴确认窗口**定义级别, 而不是用同一套枢轴事后按跨度贴标签:

| 级别 | 枢轴 left/right | 形态跨度区间 | 量度目标倍数 |
|---|---|---|---:|
| minor | 2 / 3 | 10~30 根 | 1.0 |
| major | 3 / 5 | 30~90 根 | 1.0 |
| grand | 5 / 8 | 90~250 根 | 1.25 |

---

## 2. 可信度校准层

### 2.1 两级分数的区别

| 分数 | 来源 | 含义 | 是否含未来信息 |
|---|---|---|---|
| `formed_quality` | 检测器几何判据 | 形态**长得多漂亮** | ❌ 无 (形态形成日即可算) |
| `confidence` | 校准映射 (isotonic) | 这类形态**历史上成功的概率** | ⚠️ 映射用收益训练, 但**只用于评估/筛选**, 不参与识别 |

**关键纪律**: `formed_quality` 必须严格早于突破日确定。
用突破后的收益反推形态质量是过拟合, 不是可信度。

### 2.2 校准流程

```
形态事件表 (含 formed_quality)
        │
        ├── fit 模式: 在训练区间拟合 isotonic 映射 → json
        │      输入: (formed_quality, 事后收益标签 > 0)
        │      输出: 单调不减的分段线性映射
        │
        ├── apply 模式: 给事件打 confidence + confidence_bucket
        │
        └── report 模式: walk-forward 检验
               每年只用之前的数据拟合 → 应用到当年
               报告: Brier 分数、分档命中率
```

### 2.3 关键指标

| 指标 | 定义 | 判据 |
|---|---|---|
| Brier 分数 | `mean((p - y)²)`, 越小越好 | 必须优于常数基准 |
| 分档命中率 | 按 quality 分 5 档, 各档实际命中率 | 应单调递增 |
| 方向命中率 | `(p >= 0.5) == (y == 1)` 的比例 | > 50% 说明有区分度 |

### 2.4 文件

| 文件 | 职责 |
|---|---|
| `scripts/patterns/confidence_calibration.py` | 校准 (fit/apply/report 三模式) |
| `scripts/patterns/shape_score.py` | 形态分数 → 分桶 → 波动率查表 → 风险权重 |

---

## 3. 三层信号层

### 3.1 事件生成

| 脚本 | 职责 | 输出 |
|---|---|---|
| `pivots.py` | 枢轴点识别 (left/right 窗口, `confirmed_at = pivot_at + right`) | 枢轴序列 |
| `backtest_breakouts.py` | 形态识别 + 颈线突破跟踪 | `sector_breakouts.parquet` / `stock_breakouts.parquet` |
| `scan.py` | 检测器派发 (`run_detectors`) | `PatternHit` |

**突破判据** (`breakout.py`):

```python
if is_bottom and close > neckline * (1 + breakout_tol):   # breakout_tol = 0.01
    # 底部: 收盘价突破颈线 1%
elif not is_bottom and close < neckline * (1 - breakout_tol):
    # 顶部: 收盘价跌破颈线 1%
```

**斜颈线支持** (中继形态): `neckline_slope` + `neckline_anchor_idx`,
向后兼容 (不传时行为逐字不变)。

### 3.2 信号导出

| 脚本 | 职责 | 输出位置 |
|---|---|---|
| `export_sector_signal.py` | 板块形态信号 + 成分表 | `data/sector_pattern_signal/part.parquet` (19,170 行 / 685 板块), `data/sector_constituents/part.parquet` (81,072 条) |
| `export_to_tsp_extdata.py` | 导出到 TSP ext-data | `data/ext_data/<name>/{config.json,part.parquet}` |

**信号表列**: `sector, date, pat_entry, pat_exit, pat_entry_raw, pat_exit_raw, pat_score, pattern, scale`

### 3.3 引擎侧惰性特征

| 特征 | 语义 | 实现 |
|---|---|---|
| `sector_pat_entry` | 该股所属**任一**板块命中买点 | `matrix_feature` 分发分支, 在 registry 查询**之前** |
| `sector_pat_exit` | 任一板块命中卖点 | 同上 |
| `sector_pat_score` | 命中板块的 `pat_score` 最大值 | 未命中板块用 -inf 屏蔽 |
| `sector_pat_frac` | 命中板块数 / 该股**全部**所属板块数 | 分母含无信号的板块 |

**工程约束**:

| 约束 | 实现 |
|---|---|
| 缓存独立 | 独立缓存键 `(market.timestamps,)` + `key_parts=market.symbols`, 不与 `(market.close,)` 共用 |
| fail-closed | 文件缺失/列缺失/坏 parquet → 缓存 None + logger.warning, 调用方填 0 |
| 无未来函数 | 时间轴是 int64 毫秒, 日频恒为当日零点 → `//86_400_000` 取整到日, **等值对齐, 无 shift** |
| 分钟矩阵 | **返回全 0** —— 按日期对齐会把"收盘才可知"的信号泄漏到 09:30 bar (用变异测试反证过) |
| 8 个构造点 | `MarketDataMatrix(...)` 一行未改 |

---

## 4. 策略层

### 4.1 两个策略

| 策略 | id | 选股逻辑 | 端到端 (全样本) |
|---|---|---|---:|
| 板块形态突破 | `sector_pattern_breakout` | 动量降序 (**追高**) | -70.22% |
| 板块形态突破·反向选股 | `sector_pattern_contrarian` | 反向动量 (**买超跌**) | **+28.57%** |

**选股方向检验** (`selection_direction_test.py`, 4,308 个独立事件按事件聚合):

| 分组 | H=20 超额 | H=40 超额 | 逐年 (H=40) |
|---|---:|---:|---|
| **Q1 超跌** | +4.430% (t=+13.2) | **+5.673%** (t=+18.2) | **5/5 年全正** |
| Q3 中位 | +3.537% | +5.077% | 5/5 年全正 |
| **Q5 追高** | +2.260% | +3.018% | **2/5 年为负** |

### 4.2 策略契约

```python
META = {
    "id": "sector_pattern_contrarian",
    "name": "板块形态突破·反向选股",
    "tags": ["形态", "突破", "板块", "反向", "超跌"],
    "asset_types": ["stock"],
    "timeframes": ["1d"],
    "params": [...],              # UI 可调参数
    "basic_filter": {...},        # 股票池过滤
    "scoring": {...},             # 排序公式
    "order_by": "score",
    "descending": True,
    "limit": 100,
}

EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = ["signal_sector_pattern_entry"]
EXIT_SIGNALS = ["signal_sector_pattern_exit"]
STOP_LOSS = None        # 已量化: A 股 T+1 下止损是净负值
MAX_HOLD_DAYS = 10
```

**⚠️ `research_only: true` 会让策略在库里不可见** (`/api/strategies/{id}` → 404,
screener 跳过) —— 与需求相反, 必须保持 False。

### 4.3 参数

| 参数 | 默认 | 含义 |
|---|---|---|
| `require_sector_entry` | True | 要求板块底部形态买点 |
| `min_sector_frac` | 0.2 | 最低命中板块占比 |
| `use_sector_exit` | True | 板块顶部形态跌破时离场 |
| `require_momentum` | True | 要求 20 日动量不为正 |
| `max_momentum_20d` | 0.0 | 最高 20 日动量 |
| `require_tradable` | True | 要求当日可交易 |

### 4.4 股票池过滤

```python
"basic_filter": {
    "price_min": 5, "price_max": 200,
    "market_cap_min": 20e8, "amount_min": 1e8,
    "exclude_st": True, "exclude_new_days": 60,
    "boards": ["沪主板", "深主板", "创业板", "科创板"],   # 排除北交所
}
```

**排除北交所的理由**: 10 万资金不适合交易 30% 涨跌幅 + 低流动性的标的。

### 4.5 部署流程

```
strategies/*.py  (版本控制源)
      │
      ▼  scripts/deploy_strategies.sh
external/tick-stock-panel/data/strategies/custom/   (TSP 读取目录)
      │
      ▼  POST /api/strategies/reload  (原子, 失败保留旧注册表)
      │
      ▼  Python 校验: 每个策略 id 都在注册表里 (缺失则 exit 1)
```

---

## 5. 回测与验证层

### 5.1 端到端回测

`scripts/patterns/e2e_backtest.py` —— **不走引擎**, 自己实现组合逻辑,
用于快速做消融实验 (引擎回测单次约 10 秒, 事件研究秒级)。

| 模式 | 说明 |
|---|---|
| `momentum` | **纯基线** —— 任何层级都不加形态信号 |
| `pattern` | 只用形态信号 |
| `hybrid` | 大盘 + 板块 + 个股三层 |

**关键常量**: `PATTERN_SIGNAL_TTL=10`, `STOCK_AVOID_TTL=10`, `TOP_SECTORS=3`,
`TOP_STOCKS_PER_SECTOR=2`, `MAX_POSITIONS=5`, `HOLD_DAYS=10`, `STOP_LOSS=-0.07`,
`FEE_BUY=0.0003`, `FEE_SELL=0.0008+0.0005`。

### 5.2 引擎回测 (TSP)

```bash
POST /api/backtest/strategy/run
{
  "strategy_id": "sector_pattern_contrarian",
  "start": "2022-09-30", "end": "2026-11-17",
  "matching": "open_t+1",
  "commission_pct": 0.00025, "stamp_tax_pct": 0.0005, "slippage_bps": 10.0,
  "max_positions": 5, "initial_capital": 100000, "position_sizing": "equal",
  "params": {"min_sector_frac": 0.2},
  "overrides": {"max_hold_days": 10}
}
```

### 5.3 验证脚本

| 脚本 | 验证什么 |
|---|---|
| `selection_direction_test.py` | 板块内选股方向 (超跌 vs 追高) |
| `signal_scorecard.py` | 板块层白名单 (哪些形态×级别有效) |
| `stock_signal_scorecard.py` | 个股层信号有效性 |
| `scorecard_robustness.py` | 逐年稳定性 + Bonferroni + Bootstrap 选择偏差检验 |
| `score_walkforward.py` | walk-forward 选参 |
| `confidence_calibration.py` | 可信度校准 (fit/apply/report) |
| `regime_conditional.py` | 大盘状态条件下的形态表现 |
| `sector_direct_backtest.py` | 直接买板块 vs 选股 |
| `validate_pattern_events.py` / `validate_breakouts.py` | 事件数据自检 |

### 5.4 测试

| 套件 | 命令 | 数量 |
|---|---|---:|
| Python 形态测试 | `.venv/bin/python -m pytest scripts/patterns/tests/ -q` | 100 |
| 引擎特征测试 | `backend/.venv/bin/python -m pytest tests/test_matrix_sector_pattern.py -q` | 27 |
| 前端 vitest | `pnpm test` (pattern-scan 4 + strategy-compare 7) | 11 |

---

## 6. 数据流

```
板块指数日线 (813,950 行)
    │
    ├─ pivots.find_pivots(left/right)  →  枢轴点 (含 confirmed_at)
    │
    ├─ detectors.detect_xxx(...)        →  PatternHit (quality + components)
    │
    ├─ breakout.find_breakout(...)      →  BreakoutEvent (含 formed_quality)
    │
    ├─ backtest_breakouts.py            →  sector_breakouts.parquet
    │
    └─ export_sector_signal.py          →  sector_pattern_signal/part.parquet
                                              │
                                              ├─► 引擎 matrix_feature 惰性特征
                                              │      sector_pat_entry/exit/score/frac
                                              │         │
                                              │         ▼
                                              │   strategies/sector_pattern_*.py
                                              │         │
                                              │         ▼
                                              │   POST /api/backtest/strategy/run
                                              │
                                              └─► e2e_backtest.py (消融实验)
```

---

## 7. 模块依赖与调用顺序

```
1. base.py        (常量 + PatternHit)
2. geometry.py    (工具函数)
3. detectors/*.py (依赖 1+2)
4. pivots.py      (依赖 geometry)
5. scan.py        (依赖 3, 派发)
6. breakout.py    (依赖 1)
7. backtest_breakouts.py (依赖 4+5+6)
8. export_sector_signal.py (依赖 7)
9. 引擎 matrix.py (依赖 8 的产出)
10. strategies/*.py (依赖 9 的特征)
11. deploy_strategies.sh → TSP 策略库
```

---

## 8. 扩展点

| 想加什么 | 改哪里 | 注意 |
|---|---|---|
| 新形态 | `detectors/new.py` + `base.py` 注册 + `scan.py` 派发 + `BREAKOUT_PATTERNS` | 水平颈线形态直接可用; 斜颈线需 `neckline_slope` |
| 新形态族 (中继) | `detectors/triangles.py` 风格 | 识别用斜线拟合, 突破可用水平或斜颈线 |
| 新选股逻辑 | `strategies/*.py` 的 `scoring` + `compute_signals` | 必须用**事件研究**验证, 不能凭直觉 |
| 新仓位策略 | `scripts/patterns/e2e_backtest.py` + TSP `position_sizing` | 形态分数预测波动率 → 适合等风险 |
| 新资产类别 | 形态库本身通用 | 用法分方向 (股票只做多, 期货可多空) |

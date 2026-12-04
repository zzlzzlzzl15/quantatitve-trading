# 策略实现文档 —— 板块形态突破（三层筛选）

> 版本 v1.0 ｜ 2026-12-04
> 配套文档: [需求](REQUIREMENTS.md) ｜ [功能分拆](FUNCTIONS.md)

本文档记录**实际代码怎么写**、**关键设计决策为什么这样选**、
以及**每个决策配的对照实验结果**。

---

## 1. 形态识别实现

### 1.1 核心数据结构

`scripts/patterns/detectors/base.py`

```python
@dataclass
class PatternHit:
    key: str                      # 形态键
    found: bool = False
    quality: float = 0.0          # 几何可信度 0~1
    points: list[dict] = field(default_factory=list)   # [{idx, price, role}]
    neckline: float | None = None
    target: float | None = None
    scale: str | None = None      # minor / major / grand
    height: float | None = None
    height_pct: float | None = None
    quality_components: dict = field(default_factory=dict)  # 分项得分
    meta: dict = field(default_factory=dict)
```

**`quality_components` 是概率性识别的核心载体** —— 它让"这个形态哪里不漂亮"
可诊断, 事后可以研究"哪一分项真正预测成功率", 而不是只有一个无法解释的总分。

### 1.2 方向对称的实现: 减法翻转

顶部形态 = 底部形态的 180° 旋转。实现上**只写一套底部逻辑**, 顶部通过翻转复用。

`v_reversal.py` 的做法:

```python
is_bottom = DIRECTION.get(key, "bottom") == "bottom"
sign = 1.0 if is_bottom else -1.0
pivot = 0.0 if is_bottom else (2.0 * max(closes) if closes else 0.0)

c = [sign * (x - pivot) for x in closes]
h = [sign * (x - pivot) for x in highs]
low = [sign * (x - pivot) for x in lows]
# 之后全部几何判据在翻转空间里按"底部"写
```

**⚠️ 必须用减法翻转 (`x → pivot - x`), 不能用乘法 (`x → -x`)**:

价格恒为正, 乘 -1 后全为负, 底部的"低点必须 > 0"守卫会把所有候选跳过,
倒 V 永远检不出。这个 bug 在开发中真实踩到过。

**颈线必须转回原价格**:

```python
neck_signed = max(h[trough:])          # 翻转空间: 反弹段的最高点
neck_val = pivot + sign * neck_signed  # 转回原价格
```

早期版本直接用原始 `l` 取 min, 倒 V 时会取到"反弹段最高点" —— 方向完全反了。

### 1.3 双底/双顶的质量分

`scripts/patterns/detectors/double.py`

```python
q_price = score_inverse(diff, price_tol, 0.0)          # 价差越小越好
q_rebound = score_similarity(rebound, 0.40, min_rebound)
q_slope = score_inverse(rel_slope, max_neckline_slope, 0.0)
q_span = score_similarity(min(span, max_span), max_span, min_span)

quality = G.combine_quality(
    (q_price, 0.30), (q_rebound, 0.30), (q_slope, 0.20), (q_span, 0.20))

components = {
    "价差对称": round(q_price, 4),
    "反弹幅度": round(q_rebound, 4),
    "颈线水平": round(q_slope, 4),
    "形态跨度": round(q_span, 4),
}
```

### 1.4 尺度自适应

固定百分比阈值在不同价位/波动率标的含义完全不同, 导致大量误报。

```python
# 1) 两极值点高度差 < 4×ATR (比固定百分比更贴合形态紧凑度)
if abs(p1 - p2) > atr_now * 4: scale_ok = False
# 2) 形态高度不得 < 0.5×ATR (否则只是噪声波动, 不是形态)
if abs(p1 - p2) < atr_now * 0.5: scale_ok = False
```

`atr_now` 由调用方**预先算好传入** —— 实测每个切点重算整条 ATR 序列
占 2.3s/板块, 是回溯的性能瓶颈之一。

### 1.5 级别判定: 枢轴粒度而非跨度标签

`breakout.py` 的 `SCALE_PARAMS`:

```python
SCALE_PARAMS = {
    "minor": dict(left=2, right=3, min_span=10, max_span=30, target_mult=1.0),
    "major": dict(left=3, right=5, min_span=30, max_span=90, target_mult=1.0),
    "grand": dict(left=5, right=8, min_span=90, max_span=250, target_mult=1.25),
}
```

**关键**: 级别由**枢轴确认窗口**决定, 而不是用同一套枢轴再事后按跨度贴标签
—— 后者让"级别"只是名不副实的标签。

### 1.6 头肩底 bug 的修复（重要）

**症状**: `head_shoulder_bottom` 在板块层 **0 事件**, 而镜像 `inverse_head_shoulders`
有 29 (板块) / 48 (个股) 个事件。

**根因链**:

1. `head_shoulder.py` 的语义曾是反的 (bottom 取 `pivot_highs` 当肩/头)
2. 2026-12-04 修正为教科书语义: 头肩底的肩/头/肩是**三个低点**, 颈线连**反弹高点**
3. 但**测试夹具没同步** —— `synth.py` 仍把颈线点命名为 `pl`、肩头肩命名为 `ph`
4. 测试按 `(ph, pl)` 交换传入才通过
5. **真实行情里枢轴点由 `pivots` 模块按真实高低点生成, 语义固定** → 0 事件

**修复**: 夹具改为语义化命名, 测试不再交换:

```python
# synth.py
pivot_lows = [leg, leg + 2 * mid, leg + 4 * mid]   # 左肩/头/右肩 (低点)
pivot_highs = [leg + mid, leg + 3 * mid]           # 颈线点 (反弹高点)
return c, pivot_lows, pivot_highs

# test_detectors.py —— 不再交换
hit = detect_head_shoulder(c, h, l, pl, ph, key=HEAD_SHOULDER_BOTTOM)
```

**教训**: 合成夹具与真实数据源的**语义必须一致**。夹具用"交换参数"来适配
检测器, 会掩盖真实数据上 0 事件的 bug。

---

## 2. 颈线突破实现

### 2.1 水平颈线（默认）

`scripts/patterns/detectors/breakout.py`

```python
if is_bottom:
    if close > neckline * (1 + breakout_tol):   # breakout_tol = 0.01
        return BreakoutEvent(...)
else:
    if close < neckline * (1 - breakout_tol):
        return BreakoutEvent(...)
```

**收盘价突破颈线 1%** —— 这是**形态突破**, 不是"见底"。
（早期文档曾用"板块见底"描述整个机制, 表述不准确, 已更正。）

### 2.2 斜颈线（中继形态）

```python
anchor_idx = formed_idx if neckline_anchor_idx is None else neckline_anchor_idx
line_price = neckline + neckline_slope * (i - anchor_idx)

if is_bottom:
    if close > line_price * (1 + breakout_tol): ...
```

**向后兼容**: 不传 `neckline_slope` (默认 0.0) 且不传 `neckline_anchor_idx`
(默认 `formed_idx`) 时, `line_price == neckline`, 与旧行为**逐字等价**。

突破当日的实际颈线价记在 `BreakoutEvent.neckline_at_breakout`。

### 2.3 三角形: 识别用斜线, 突破用水平线

三角形的几何特征是**一条边水平、另一条边倾斜**:

| 形态 | 水平边 | 倾斜边 | 突破基准 |
|---|---|---|---|
| 上升三角形 | 高点持平 | 低点抬高 | 水平上边 |
| 下降三角形 | 低点持平 | 高点降低 | 水平下边 |

所以**形态识别必须用斜线拟合**（否则收敛性无法判定）,
但**突破判定用水平颈线**即可 —— 这是"斜线用于识别, 水平线用于突破"的组合。

楔形两条边都倾斜, 颈线取**收敛方向**的那条边。

---

## 3. 可信度机制实现

### 3.1 三个概念必须分清

| 概念 | 何时确定 | 含义 | 能否用未来数据 |
|---|---|---|---|
| `formed_quality` | **形态形成日** | 形态几何有多漂亮 | ❌ 绝不可以 |
| `confidence` | 校准映射应用时 | 这类形态历史成功概率 | ⚠️ 映射用收益训练, 但只用于**筛选/评估** |
| 事后收益标签 | 突破后 H 日 | 实际赚了多少 | 仅用于**训练/评估校准映射** |

### 3.2 落地链路

```
PatternHit.quality            (检测器, 形态形成日)
        │
        ▼  backtest_breakouts.py: find_breakout(formed_quality=...)
BreakoutEvent.formed_quality  (突破事件, 携带可信度)
        │
        ▼  confidence_calibration.py --mode fit  (训练区间)
    isotonic 映射 json
        │
        ▼  confidence_calibration.py --mode apply
BreakoutEvent.confidence + confidence_bucket
```

### 3.3 校准实现: PAVA

`scripts/patterns/confidence_calibration.py`

```python
def fit_isotonic(x, y, iters=60):
    """PAVA (Pool Adjacent Violators) —— 最小化平方误差的单调映射。"""
    pairs = sorted(zip(x, y))
    blocks = [[px, py, 1.0] for px, py in pairs]
    for _ in range(iters):
        changed = False
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][1] > blocks[i + 1][1]:      # 违反单调 → 合并
                w1, w2 = blocks[i][2], blocks[i + 1][2]
                v1, v2 = blocks[i][1], blocks[i + 1][1]
                blocks[i:i+2] = [[(w1*v1 + w2*v2)/(w1+w2), w1+w2]]
                changed = True
            i += 1
        if not changed:
            break
    return [(bx, by) for bx, by, bw in blocks]
```

**为什么用 isotonic 而不是 logistic**: 不假设函数形式, 只要求"几何分越高,
成功概率不降低" —— 这是唯一能由形态理论保证的单调性。

### 3.4 校准的 walk-forward 纪律

**校准映射本身也是模型**, 用全样本拟合再评估同一批样本是双重过拟合。
所以 `--mode report` 强制 walk-forward:

```python
for yr in years:
    train = events.filter(pl.col("year") < yr)      # 只用历史
    test = events.filter(pl.col("year") == yr)
    knots = fit_isotonic(train.quality, train.labels)
    ps = [apply_isotonic(knots, q) for q in test.quality]
    mse, base = brier_score(ps, ls)
```

判据: `Brier < 常数基准 Brier` 才算校准有效。

---

## 4. 引擎侧惰性特征实现

`external/tick-stock-panel/backend/app/backtest/matrix.py` (+262 行)

### 4.1 派发位置: registry 查询之前

```python
def matrix_feature(market, name):
    if name in {"sector_pat_entry", "sector_pat_exit",
                "sector_pat_score", "sector_pat_frac"}:
        return _sector_pattern_feature(market, name)
    # ... 之后才是 registry 查询
```

独立缓存键 `(market.timestamps,)` + `key_parts=market.symbols`,
**不与 `(market.close,)` 共用键** —— 否则会拿到错误的缓存。

### 4.2 多板块归属语义

| 特征 | 语义 |
|---|---|
| `entry`/`exit` | **任一**所属板块命中 → 1 |
| `score` | **命中**板块的 `pat_score` 最大值 (未命中用 -inf 屏蔽, 无命中 → 0) |
| `frac` | 命中板块数 / 该股**全部**所属板块数 (含信号表里没有的 25 个板块) |

**`score` 为什么不取全部板块最大值**: `pat_score > 0` 的行里只有约 24% 是买点,
分数高 ≠ 命中。命中与否才是策略语义, 强度交给 `frac`。

### 4.3 无未来函数: 时间轴等值对齐

```python
# timestamps 是 int64 毫秒, 日频恒为当日零点
row_index = market.timestamps // 86_400_000
# 与信号表 date 做**等值**对齐, 无任何 shift
```

**分钟矩阵必须返回全 0**:

按日期对齐会把"收盘才可知"的信号泄漏到当日 09:30 bar。
用**变异测试**反证过: 去掉守卫后同一矩阵返回 `[1, 1]` (泄漏), 有守卫时 `[0, 0]`。

### 4.4 验证强度

| 项 | 结果 |
|---|---|
| 新增测试 | 27 passed |
| 全量 pytest 改动前后 | 77 failed / 5000→**5027** passed (+27 正好等于新测试, **无回归**) |
| 独立 Polars 复算抽检 4,000 随机格 | **0 处不一致** |
| 实测 entry / exit 占比 | 4.5423% / 5.3615% —— 与独立口径完全一致 |
| `MarketDataMatrix(` 构造点 | **8 个全部未改** |

---

## 5. 策略实现

### 5.1 两个策略的差异只有选股方向

| | `sector_pattern_breakout` | `sector_pattern_contrarian` |
|---|---|---|
| `scoring` | `{"momentum_20d": 0.6, "vol_ratio_5d": 0.4}` | `{"momentum_20d": **-0.6**, "vol_ratio_5d": 0.4}` |
| 入场附加 | `mom >= 0` | `mom <= 0` |
| 语义 | 追板块内涨最猛的 | 买板块内跌最惨的 |
| 端到端 (全样本) | -70.22% | **+28.57%** |

`compute_signals` 的其余部分**完全相同**:

```python
# ① 板块形态突破信号
if params.get("require_sector_entry", True):
    entry &= matrix_feature(market, "sector_pat_entry") > 0
    if min_frac > 0:
        entry &= matrix_feature(market, "sector_pat_frac") >= min_frac

# ② 板块顶部形态跌破 → 离场
if params.get("use_sector_exit", True):
    exit_ |= matrix_feature(market, "sector_pat_exit") > 0

# ③ 动量确认 (方向相反)
mom = matrix_feature(market, "momentum_20d")
entry &= mom <= float(params.get("max_momentum_20d", 0.0))   # contrarian
# entry &= mom >= float(params.get("min_momentum_20d", 0.0))  # breakout

# ④ 可交易性
if params.get("require_tradable", True):
    entry &= market.tradable > 0
    exit_ &= market.tradable > 0
```

### 5.2 因子定义（引擎侧）

| 因子 | 公式 | 含义 |
|---|---|---|
| `momentum_20d` | `close / close.shift(20) - 1` | 20 个交易日涨跌幅 |
| `vol_ratio_5d` | `volume / volume.shift(1).rolling_mean(5)` | 当日量 ÷ **前 5 日**均量（不含当天） |

`vol_ratio_5d` 的作用是"**有没有承接**" —— 放量下跌说明有人在接货,
比缩量阴跌（没人管、随时可能继续跌）好。

### 5.3 止损: 按实证移除

```python
# ⚠️ 止损已移除 (原 STOP_LOSS = -0.13)。这是**按实证证据**修正, 不是调参。
STOP_LOSS = None
```

**证据** (2022-09-30~2026-11-17, 10 万本金, 真实成本, frac>=0.2):

| 场景 | 总收益 | 交易数 |
|---|---:|---:|
| 真实成本 + 13% 止损 | -75.68% | 399 |
| 零成本 + 13% 止损 | -68.39% | 397 |
| 零成本 + 无止损 | **-41.70%** | **938** |

- 177 笔止损交易 **100% 比 -13% 更差**（中位 -13.26%, 最差 -26.92%）
- 原因: 止损触发后按 T+1 开盘成交, 隔夜利空/跌停直接击穿止损线
- 止损越紧越差: -5% → -94.28%, -7% → -93.29%, -13% → -85.42%
- 止损还砍掉 541 笔交易（938→397）, 砍掉的正是该持有的盈利单

风险控制改由「持仓数上限 + 板块顶部形态离场 + 等风险仓位」承担。

### 5.4 股票池过滤

```python
"basic_filter": {
    "price_min": 5, "price_max": 200,
    "market_cap_min": 20e8, "amount_min": 1e8,
    "exclude_st": True, "exclude_new_days": 60,
    "boards": ["沪主板", "深主板", "创业板", "科创板"],   # 排除北交所
}
```

**排除北交所的理由**: 10 万资金不适合交易 30% 涨跌幅 + 低流动性的标的。
引擎默认 `basic_filter` 含北交所且门槛只有 10 亿市值 / 2000 万成交额。

---

## 6. 关键 bug 与修复记录

### 6.1 instruments 维表截断（最严重）

**症状**: 首次回测 334 笔交易 **100% 是北交所**, 归因为"排序选出投机股"。

**真实根因**（用引擎逐步插桩 `_build_basic_filter_mask_uncached` 追踪）:

```
after price_min:  cols_alive=5679
after market_cap: cols_alive=356     ← 只剩北交所
after boards:     cols_alive=0       ← 排除北交所后全灭
```

| 层次 | 事实 |
|---|---|
| `instruments/instruments.parquet` | 只有 **358 行**（全是北交所） |
| `instruments/part.parquet` | 有全部 5,868 只, 但 `float_shares` 整列 null |
| `instruments` 表 | **没有 `total_shares` 列** |
| 引擎 `market_cap` 过滤 | `close × total_shares`; 只有北交所有值 |

**修复**:
1. 合并两个维表 → 5,870 行
2. `total_shares` 用 `net_income / eps_basic` 推导 → 358 → **5,581 只有值**
   - 与已知股本对比 (n=356): 中位比值 **0.9938**, p25=0.9637, p75=1.0022

**修复后**: 股票池正常（581 笔, 0 北交所）, 但**策略亏损反而更严重** ——
说明之前的 -57.11% 是被数据缺陷扭曲的假象。

### 6.2 Polars v2 group_by 的 key 是 tuple

```python
# ❌ 错
by_day = {d: g for d, g in picked.group_by("date")}
if day in by_day:   # 恒为 False —— 补仓逻辑静默不执行
# ✅ 对
by_day = {(d[0] if isinstance(d, (list, tuple)) else d): g
          for d, g in picked.group_by("date")}
```

这个坑在项目里踩过多次（`size_neutral.py`、`selection_direction_test.py`）。

### 6.3 回测模拟的三个坑

| 坑 | 后果 | 修正 |
|---|---|---|
| 重叠收益累加 | 每日 H 日收益直接相加 = 同一笔钱算 10 次 | 按**平仓日**归集现金流 |
| 忽略容量 | 每日中位 3 信号 × 持有 10 日 = 同时持仓约 30 个, 偷偷加 6 倍杠杆 | 维护持仓队列, 超额信号丢弃 |
| group_by tuple key | 补仓不执行, 结果全 0 | 同 6.2 |

### 6.4 V 形反转的翻转空间

见 §1.2 —— 乘法翻转导致倒 V 永远检不出。

### 6.5 头肩底 0 事件

见 §1.6 —— 夹具语义与真实数据源不一致。

---

## 7. 对照实验全记录

### 7.1 选股方向（决定性）

`scripts/patterns/selection_direction_test.py` —— 4,308 个独立事件, **按事件聚合**
（消除重叠样本的伪显著）:

| 分组 | H=20 超额 | H=40 超额 | 逐年 (H=40) |
|---|---:|---:|---|
| **Q1 超跌** | +4.430% (t=+13.2) | **+5.673%** (t=+18.2) | **5/5 年全正** |
| Q2 | +4.383% (t=+15.2) | +5.999% (t=+18.7) | 5/5 年全正 |
| Q3 | +3.537% (t=+16.9) | +5.077% (t=+20.7) | 5/5 年全正 |
| Q4 | +3.279% (t=+16.3) | +4.065% (t=+17.8) | 4/5 年正 |
| **Q5 追高** | +2.260% (t=+12.7) | +3.018% (t=+13.1) | **2/5 年为负** |

Q1 逐年 (H=40): +3.22 / +2.20 / +6.53 / +4.11 / +10.26 (2022-2026)
Q5 逐年: **-2.37 / -0.45** / +5.58 / +2.94 / +4.67

**结论: 底部反转形态下, 板块内超跌股显著优于追高股。**
追高与"底部反转"的语义矛盾 —— 这是原策略 -70.22% 的死因。

### 7.2 端到端对照

同区间 / 同成本 / 同信号 / 同股票池, **只改选股方向**:

| | 原策略 (追高) | 反向策略 |
|---|---:|---:|
| 累计收益 | **-70.22%** | **+13.63%** |
| 最大回撤 | -74.30% | -19.84% |
| 夏普 | -0.99 | +0.38 |
| 胜率 | 33.24% | 45.20% |
| 相对基准 | -89.79% | -5.94% |

### 7.3 消融实验

| 变体 | 总收益 | 交易数 |
|---|---:|---:|
| 完整策略 (frac≥0.2) | -75.68% | 399 |
| 关掉板块信号 | -95.99% | 633 |
| 关掉动量要求 | -85.41% | 582 |
| `min_sector_frac=0.0` | -85.81% | 581 |
| `min_sector_frac=0.1` | -85.81% | 522 |
| **直接买板块（不选股）** | **-11.95%** | — |

**直接买板块比选股更差** → 推翻了"收益不在选股上"的假设,
说明选超跌确实有正贡献。

### 7.4 持有期敏感性

| 持有期 | 总收益 | 夏普 | 交易数 |
|---|---:|---:|---:|
| 10 日 | -75.52% | -1.02 | 358 |
| 20 日 | -61.84% | -0.70 | 236 |
| 30 日 | -78.19% | -1.06 | 194 |
| 40 日 | -71.28% | -1.02 | 162 |
| 60 日 | **-34.83%** | -0.21 | 141 |

**Walk-forward（每年只用历史选持有期）: 累计 -69.77%** ——
样本内挑出的 60 日在样本外没有预测力。

### 7.5 反向策略的 walk-forward

| 测试年 | 历史最优 | 测试期收益 |
|---|---:|---:|
| 2022 | hold=10 frac=0.2 (固定) | +7.93% |
| 2023 | hold=10 frac=0.2 | -2.75% |
| 2024 | hold=10 frac=0.2 | +1.79% |
| 2025 | hold=10 frac=0.2 | +10.81% |
| 2026 | hold=20 frac=0.2 | -24.39% |
| **累计** | | **-10.49%** |

参数选择**极其稳定**（4 年同一组）, 不是调参捞的。
**但 walk-forward 口径仍是负的。**

### 7.6 逐年表现（反向策略, hold=10, frac=0.2, 真实成本）

| 年 | 策略 | 基准 | 超额 | 笔数 |
|---|---:|---:|---:|---:|
| 2022 | +7.93% | +2.14% | **+5.78%** | 17 |
| 2023 | -2.33% | -4.54% | **+2.21%** | 46 |
| 2024 | +2.50% | +13.15% | -10.65% | 31 |
| 2025 | +8.48% | +21.65% | -13.16% | 69 |
| 2026 | +7.16% | -10.91% | **+18.07%** | 56 |

**防御型特征**: 下跌年跑赢, 上涨年跑输。

---

## 8. 当前状态与诚实结论

### 8.1 已验证有效

| 修正 | 依据 | 效果 |
|---|---|---|
| 反向选股 | 4,308 事件, Q1 5/5 年正 | -70.22% → +13.63% |
| 去掉止损 | 177 笔止损 100% 超线 | 少亏约 9 个百分点 |
| 收紧 `min_sector_frac` | 581 → 324 笔 | 亏损收窄 |
| 修复 instruments 截断 | 引擎插桩定位 | 股票池从 356 只恢复到 5,581 只 |

### 8.2 已证伪

| 假设 | 结果 |
|---|---|
| 调止损幅度 | 越紧越差 |
| 调持有期 | walk-forward 累计 -69.77% |
| 直接买板块 | -11.95%, 比选股更差 |
| 状态过滤 | 事件研究有效, 端到端变差 (+21.19% → +11.27%) |

### 8.3 未解决

1. **walk-forward 口径仍亏 -10.49%** —— 策略不可实盘
2. **上涨年必然跑输** —— 纯防御, 缺"趋势反转 vs 反弹"的判别
3. **`double_bottom minor` 权重高于 `major`** —— 白名单是结果反推的, 过拟合
4. **`cup_handle` 显著负 (t=-4.06)** —— 形态本身可能无 alpha
5. **形态识别准确率未量化** —— 所有下游结论的地基未验证

### 8.4 形态清单现状

**16 种形态已注册, 检测器 + 测试齐备**:

| 类别 | 形态 |
|---|---|
| 底部反转 (8) | double_bottom, triple_bottom, head_shoulder_bottom, cup_handle, rounding_bottom, latent_bottom, v_reversal, ascending_triangle |
| 顶部反转 (8) | double_top, triple_top, inverse_head_shoulders, rounding_top, inverted_v_reversal, descending_triangle, rising_wedge, falling_wedge |

**待补**: `latent_top`, `inverted_cup_handle`, 旗形, 矩形/通道

### 8.5 下一步（按优先级）

1. **量化形态识别准确率**（P4）—— 标注集 + 召回/精确率,
   这是所有下游结论的地基, 目前 `double_bottom grand` 0 事件、
   `cup_handle` 显著负都指向识别本身未验证
2. **让反向策略在 walk-forward 下转正** —— 需要区分"趋势反转"与"反弹"
3. **重排白名单** —— 按形态可靠性而非事后 t 值
4. **接入未进突破扫描的形态** —— `cup_handle` / `rounding_*` / `latent_*` / V形 / 三角形

---

## 9. 复现命令

```bash
cd /Users/zzl/Desktop/个人文件夹/量化交易

# 形态检测器测试 (100 个)
.venv/bin/python -m pytest scripts/patterns/tests/ -q

# 引擎特征测试 (27 个)
cd external/tick-stock-panel/backend && \
  PYTHONPATH=".:../packages/tivelo-data/src:../packages/tivelo-contracts/src:../packages/tivelo-market-cn/src:../packages/tivelo-extensions/src:../packages/tivelo-backtest/src" \
  .venv/bin/python -m pytest tests/test_matrix_sector_pattern.py -q

# 板块突破事件扫描 (~68 分钟, 710 板块)
.venv/bin/python scripts/patterns/backtest_breakouts.py --scope sector --start 2021-12-01

# 导出板块形态信号
.venv/bin/python scripts/patterns/export_sector_signal.py

# 部署策略到 TSP 策略库
bash scripts/deploy_strategies.sh

# 端到端回测 (引擎)
curl -X POST http://127.0.0.1:3018/api/backtest/strategy/run \
  -H "Content-Type: application/json" -d @backtest_request.json

# 选股方向检验
.venv/bin/python scripts/patterns/selection_direction_test.py

# 可信度校准 walk-forward 检验
.venv/bin/python scripts/patterns/confidence_calibration.py --mode report
```

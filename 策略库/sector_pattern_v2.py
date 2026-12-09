"""板块形态突破 v2 —— 宽召回 · 回避优先 · 反向选股。

## 与 v1 (`sector_pattern_breakout` / `sector_pattern_contrarian`) 的关系

v2 是**并行**版本: v1 的信号表 (`data/sector_pattern_signal/`)、v1 的引擎特征
(`sector_pat_entry/exit/score/frac`)、v1 的策略文件一律不动,
两套策略可以同时挂在引擎里互不干扰。

v2 换了三件事, 每一件都有实测依据:

| 变化 | v1 | v2 | 依据 |
|---|---|---|---|
| **召回** | default 档几何判据 | **wide 档** (价差/反弹/颈线斜率/ATR 全部放宽) + **修正后的头肩底检测器** | 旧的 `head_shoulder_bottom` 把肩/头接到了枢轴**高点**上 (与教科书相反), 板块层 **0 条事件** —— 头肩底是形态引擎里最经典的底部形态, 却一直是空的。修正后同批标的事件数 ×2。 |
| **规则** | 全样本白名单 | **walk-forward 白名单** (每年的白名单只用该年之前的数据挖), 直接烘进信号表 | v1 的全样本白名单含选择偏误: 端到端 +21.19% 在 walk-forward 下变成 **-9.27%** (docs/SHAPE_SCORE_POSITION_SIZING.md §2.2)。v2 的信号表**本身就是样本外的**。 |
| **选股** | 追高 (momentum 降序) 或超跌 (-momentum) | **反向动量** 为默认, 权重可调 | 板块层事件研究: 板块形态买点后, 板块内**超跌**股 H=40 超额 +5.673% (5/5 年为正), **追高**股只有 +3.018% (2/5 年为负)。 |

## ⚠️ v2 仍然没有解决什么

**形态层的方向性 alpha 依然没有被证明。** 具体地说:

- 静态白名单逐年翻号 (17 个组合只有 1 个符号稳定);
- 机器学习在形态层没有样本外信号 (LightGBM OOS IC = +0.014, top-20 t = +0.29);
- **检索层 (点时 kNN 条件均值) 同样没有** —— 合并 OOS IC = -0.005,
  日频 top-20 与随机零假设完全一致 (p = 0.48);
- 形态分数稳定预测的是**波动率**, 不是方向。

所以 v2 的形态层只承担两件事:
1. **回避** —— 顶部形态跌破颈线后回避 (全仓库唯一逐年站得住的形态信号);
2. **排序/等风险** —— 形态分数进排序, 不做方向择时。

方向决策交给**反向动量**选股 (第 3 层), 这也是目前唯一被事件研究支持的方向。

## 数据从哪来

引擎惰性特征 (由 `scripts/patterns/export_sector_signal_v2.py` 生成):

- `sector_pat_v2_entry` —— 当日有**当年白名单内**的底部形态颈线突破 (买点)
- `sector_pat_v2_exit`  —— 当日有**当年回避集合内**的顶部形态跌破颈线 (离场)
- `sector_pat_v2_score` —— 形态分数 0~100 (只用于排序 / 等风险仓位)
- `sector_pat_v2_frac`  —— 命中板块数 / 该股全部所属板块数 (收紧用)

来源表: `data/sector_pattern_signal_v2/part.parquet`
(事件来自 `reports/pattern_events/v2/sector_breakouts.parquet`,
 wide 档 + 修正后的检测器; 白名单来自 `reports/pattern_events/v2/yearly_whitelists.json`)。

⚠️ 一只股票平均属于 **14.5 个板块** (同花顺概念+行业混合分类, 中位 12, 最多 68),
所以「任一板块命中」偏松 —— 用 `min_v2_frac` 按命中板块占比收紧。

## 时序口径

`date` 列 = 形态**突破日**, 收盘时才可知 (颈线由已确认枢轴算出,
枢轴确认滞后 `confirmed_at = pivot_at + right`)。矩阵特征按日期**原样对齐**,
**不做 shift** —— T+1 开盘成交由引擎统一处理 (与其它 matrix_native 策略一致)。
"""
import numpy as np

from app.backtest.matrix import (
    MarketDataMatrix,
    SignalMatrix,
    make_signal_matrix,
    matrix_feature,
)

META = {
    "id": "sector_pattern_v2",
    "name": "板块形态突破 v2 (宽召回·回避优先)",
    "description": (
        "板块指数出现**当年 walk-forward 白名单内**的底部形态颈线突破时, "
        "在该板块成分股里按**反向动量**选股 (买超跌, 不买追高); "
        "板块出现顶部形态跌破颈线时离场。\n"
        "v2 相对 v1 的三处改动: (1) 召回层放宽 (wide 档) 且修正了头肩底检测器的"
        "枢轴方向 bug —— 旧实现让头肩底在板块层 0 事件; "
        "(2) 白名单改为 walk-forward (每年只用该年之前的数据挖), 信号表本身即样本外; "
        "(3) 选股方向默认为反向动量 (超跌股 H=40 超额 +5.67%, 5/5 年为正)。\n"
        "⚠️ 形态层的方向性 alpha 仍未被证明: 静态白名单逐年翻号, LightGBM 与"
        "点时 kNN 检索层的样本外 IC 均为 0。形态层只承担**回避**与**等风险排序**。"
    ),
    "tags": ["形态", "突破", "板块", "v2", "反向", "超跌"],
    "asset_types": ["stock"],
    "timeframes": ["1d"],
    "params": [
        {
            "id": "require_v2_entry",
            "label": "要求 v2 底部形态买点",
            "type": "bool",
            "default": True,
        },
        {
            "id": "min_v2_frac",
            "label": "最低命中板块占比",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 0.5,
            "step": 0.05,
        },
        {
            "id": "use_v2_exit",
            "label": "v2 顶部形态跌破时离场",
            "type": "bool",
            "default": True,
        },
        {
            "id": "max_momentum_20d",
            "label": "最高 20 日动量 (硬排除追高股; 0 = 只买不涨的)",
            "type": "float",
            "default": 0.0,
            "min": -0.3,
            "max": 0.3,
            "step": 0.01,
        },
        {
            "id": "selection_momentum_weight",
            "label": "选股动量权重 (负=买超跌, 正=追高)",
            "type": "float",
            "default": -0.6,
            "min": -1.0,
            "max": 1.0,
            "step": 0.1,
        },
        {
            "id": "selection_vol_weight",
            "label": "选股量能权重 (避开跌不动的僵尸股)",
            "type": "float",
            "default": 0.4,
            "min": 0.0,
            "max": 1.0,
            "step": 0.1,
        },
        {
            "id": "shape_score_weight",
            "label": "形态分数进排序的权重 (0=关闭; 分数预测波动率, 不预测方向)",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 0.5,
            "step": 0.005,
        },
        {
            "id": "require_tradable",
            "label": "要求当日可交易",
            "type": "bool",
            "default": True,
        },
    ],
    # 排除北交所: 10 万资金不适合 30% 涨跌幅的低流动性标的
    "basic_filter": {
        "price_min": 5,
        "price_max": 200,
        "market_cap_min": 20e8,
        "amount_min": 1e8,
        "exclude_st": True,
        "exclude_new_days": 60,
        "boards": ["沪主板", "深主板", "创业板", "科创板"],
    },
    # 空 scoring ⇒ 引擎用 compute_signals 返回的 score (方向可由参数切换)。
    # 若这里填了因子权重, 引擎会**忽略**本策略算的分数, 选股方向就锁死了。
    "scoring": {},
    "order_by": "score",
    "descending": True,
    "limit": 100,
}

EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = ["signal_sector_pattern_v2_entry"]
EXIT_SIGNALS = ["signal_sector_pattern_v2_exit"]

# 无止损: 13% 止损在 A 股 T+1 制度下是净负值 (100% 的止损笔比 -13% 更差),
# 实测去掉止损少亏约 9 个百分点。参见 docs/STRATEGY_SECTOR_PATTERN_BREAKOUT.md §5.5。
STOP_LOSS = None
# 持有期 10 日来自形态检验的主口径 (H=10)。
MAX_HOLD_DAYS = 10


def _row_normalize(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """逐行 min-max 归一化 (与引擎 build_matrix_score 同口径), 只在 mask 内统计。

    这样不同量纲的因子 (动量是百分比, 量比是倍数) 可以直接加权求和。
    整行没有有效值 (或所有值相同) ⇒ 该行输出 0, 不参与排序。
    """
    big = np.where(mask, values, np.inf)
    small = np.where(mask, values, -np.inf)
    row_max = big.max(axis=1, keepdims=True)
    row_min = small.min(axis=1, keepdims=True)
    span = row_max - row_min
    usable = mask & np.isfinite(span) & (span > 0)
    safe_span = np.where(usable, span, 1.0)
    return np.where(usable, (values - row_min) / safe_span, 0.0).astype(np.float32)


class SectorPatternV2MatrixStrategy:
    def required_fields(self) -> frozenset[str]:
        return frozenset({"close", "volume"})

    def required_warmup_bars(self, params: dict) -> int:
        del params
        # 动量 20 日 + 余量; 板块信号是日期对齐的, 不需要预热
        return 30

    def compute_signals(self, market: MarketDataMatrix, params: dict) -> SignalMatrix:
        entry = np.ones(market.shape, dtype=bool)
        exit_ = np.zeros(market.shape, dtype=bool)

        # ── v2 板块形态信号 (引擎惰性计算, 数据缺失时 fail-closed 为 0) ──
        if params.get("require_v2_entry", True):
            entry &= matrix_feature(market, "sector_pat_v2_entry") > 0
            min_frac = float(params.get("min_v2_frac", 0.2))
            if min_frac > 0:
                entry &= matrix_feature(market, "sector_pat_v2_frac") >= min_frac

        if params.get("use_v2_exit", True):
            exit_ |= matrix_feature(market, "sector_pat_v2_exit") > 0

        # ── 可交易性 ──
        if params.get("require_tradable", True):
            entry &= market.tradable > 0
            exit_ &= market.tradable > 0

        # ── 硬排除追高股 ──
        # 板块形态买点后, 板块内**超跌**股的 H=40 超额 +5.673% (5/5 年为正),
        # **追高**股只有 +3.018% (2/5 年为负)。仅靠排序权重不够 ——
        # 权重只是把追高股排到后面, 它们仍然会被买进来 (池子小的时候尤其明显);
        # 必须**硬排除**动量为正的标的。
        mom = matrix_feature(market, "momentum_20d").astype(np.float32)
        max_mom = float(params.get("max_momentum_20d", 0.0))
        if max_mom is not None:
            entry &= mom <= max_mom

        # ── 选股分数: 反向动量 + 量能 ──
        w_mom = float(params.get("selection_momentum_weight", -0.6))
        w_vol = float(params.get("selection_vol_weight", 0.4))
        w_shape = float(params.get("shape_score_weight", 0.0))
        volr = matrix_feature(market, "vol_ratio_5d").astype(np.float32)
        universe = np.isfinite(mom) & np.isfinite(volr)
        score = (w_mom * _row_normalize(mom, universe)
                 + w_vol * _row_normalize(volr, universe))
        # 形态分数只参与排序 (它预测波动率, 不预测方向) —— 默认权重 0。
        # ⚠️ 注意: 形态分数是 0~100, 而上面两项是 0~1, 所以 shape_score_weight
        #    一旦 > 0.005 就**完全压过**动量与量能 —— 它不是"微调", 是"换排序键"。
        #    打开它的效果 (端到端 -34.7% → +13.7%) **逐年翻号**
        #    (2024 +9.9% / 2025 +45.2% / 2026 -25.9%), 属于在测试窗上选参,
        #    默认关闭。需要时显式打开, 并自己承担样本外风险。
        if w_shape:
            score = score + w_shape * matrix_feature(market, "sector_pat_v2_score").astype(np.float32)

        return make_signal_matrix(
            market.shape,
            entry=entry.astype(np.uint8),
            exit=exit_.astype(np.uint8),
            score=score.astype(np.float32),
            entry_signal_code=np.where(entry, 0, -1).astype(np.int16),
            exit_signal_code=np.where(exit_, 0, -1).astype(np.int16),
            entry_signal_ids=("signal_sector_pattern_v2_entry",),
            exit_signal_ids=("signal_sector_pattern_v2_exit",),
        )


MATRIX_STRATEGY = SectorPatternV2MatrixStrategy()

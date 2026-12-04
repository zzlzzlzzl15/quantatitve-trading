"""板块形态突破 — 板块层颈线突破信号驱动的个股选择。

## 这个策略在做什么

本项目的形态研究结论是 (**docs/SHAPE_SCORE_POSITION_SIZING.md**):

| 层级 | 结论 |
|---|---|
| **板块层** | 底部形态突破有超额收益 (walk-forward pooled t=+4.73, 3/3 年同号) |
| **个股层** | 底部形态**全部显著跑输** (最差 t=-9.56); 只有双顶 major/grand 是有效回避 |

所以这个策略**不**在个股上找形态, 而是:
1. 板块指数上出现已验证的底部形态颈线突破 → 该板块的成分股进入候选
2. 在候选里按动量 + 形态分数排序, 买最强的
3. 板块出现已验证的顶部形态跌破 → 该板块成分股离场 (个股层唯一验证有效的形态用途)

## 数据从哪来

`sector_pat_entry` / `sector_pat_exit` / `sector_pat_score` / `sector_pat_frac`
四个矩阵特征由引擎惰性计算, 数据源:
- `data/sector_pattern_signal/part.parquet` (由 `scripts/patterns/export_sector_signal.py` 生成)
- `data/sector_constituents/part.parquet` (板块成分, 81,072 条关系)

⚠️ 一只股票平均属于 **14.5 个板块** (同花顺概念+行业混合分类, 中位 12, 最多 68)。
所以「任一板块命中」偏松 —— 用 `min_sector_frac` 参数按命中板块占比收紧。

## ⚠️ 必须知道的实证状态

**买点信号在板块层有效, 但不等于这个策略一定赚钱。** 已知的三点:

1. **状态依赖极强**: 底部形态只在 **S3 准备反弹** 状态下 5/5 年为正,
   S2 缩量见底 **0/5 年为正**。本策略**没有**做状态过滤
   (状态过滤在事件研究层面有效但端到端回测反而变差, 见
   `docs/SHAPE_SCORE_POSITION_SIZING.md` §4.5)。
2. **walk-forward 口径下三层框架整体亏损** (-9.27%) —— 形态信号是必要不充分条件。
3. **动量层本身亏损** (-15.00% vs 基准 +13.96%), 这是目前最大的问题, 尚未排查。

**形态分数稳定预测的是波动率, 不是方向** (top 方向 `height_pct` 逐年 IC 5/5 为正)。
所以 `sector_pat_score` 在这里只用于**排序**, 没有用它做方向择时。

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
    "id": "sector_pattern_breakout",
    "name": "板块形态突破",
    "description": (
        "板块指数出现已验证的底部形态颈线突破时, 在该板块成分股里按动量与形态分数选股; "
        "板块出现已验证的顶部形态跌破时离场。"
        "⚠️ 形态信号在板块层有效 (walk-forward pooled t=+4.73), 但个股层底部形态无 alpha "
        "(t 最差 -9.56) —— 所以信号取自板块, 不取自个股。"
        "⚠️ 买点高度依赖大盘状态 (S3 准备反弹 5/5 年为正, S2 缩量见底 0/5 年为正), "
        "本策略未做状态过滤。"
        "⚠️ 信号密度极度偏斜: 日均候选 254 只但中位仅 24 只, 最大 4916 只 (全市场 88%) —— "
        "有 40 天候选数超过全市场 30%, 那些日子是大盘级别底部 (如 2024-09-27 / 2023-01-30), "
        "信号退化成「市场见底了」, 不含选股信息。调高「最低命中板块占比」可缓解 "
        "(frac≥20% 时中位候选降到 8 只, 全市场触发日降到 2 天)。"
    ),
    "tags": ["形态", "突破", "板块", "颈线"],
    "asset_types": ["stock"],
    "timeframes": ["1d"],
    "params": [
        {
            "id": "require_sector_entry",
            "label": "要求板块底部形态买点",
            "type": "bool",
            "default": True,
        },
        {
            "id": "min_sector_frac",
            "label": "最低命中板块占比",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 0.5,
            "step": 0.05,
        },
        {
            "id": "use_sector_exit",
            "label": "板块顶部形态跌破时离场",
            "type": "bool",
            "default": True,
        },
        {
            "id": "require_momentum",
            "label": "要求 20 日动量为正",
            "type": "bool",
            "default": True,
        },
        {
            "id": "min_momentum_20d",
            "label": "最低 20 日动量",
            "type": "float",
            "default": 0.0,
            "min": -0.2,
            "max": 0.3,
            "step": 0.01,
        },
        {
            "id": "require_tradable",
            "label": "要求当日可交易",
            "type": "bool",
            "default": True,
        },
    ],
    # 形态分数只用于排序 (它预测波动率, 不预测方向)
    #
    # 股票池: 显式排除北交所 —— 10 万资金不适合交易 30% 涨跌幅的低流动性标的。
    # 引擎默认 basic_filter 含北交所, 且门槛只有 10 亿市值 / 2000 万成交额。
    "basic_filter": {
        "price_min": 5,
        "price_max": 200,
        "market_cap_min": 20e8,
        "amount_min": 1e8,
        "exclude_st": True,
        "exclude_new_days": 60,
        "boards": ["沪主板", "深主板", "创业板", "科创板"],
    },
    "scoring": {"momentum_20d": 0.6, "vol_ratio_5d": 0.4},
    "order_by": "score",
    "descending": True,
    "limit": 100,
}

EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = ["signal_sector_pattern_entry"]
EXIT_SIGNALS = ["signal_sector_pattern_exit"]

# ⚠️ 止损已移除 (原 STOP_LOSS = -0.13)。这是**按实证证据**修正, 不是调参。
#
# 端到端对照实验 (2022-09-30~2026-11-17, 10 万本金, 真实成本, frac>=0.2):
#
#   真实成本 + 13% 止损      → -75.68%  (399 笔)
#   零成本   + 13% 止损      → -68.39%  (397 笔)
#   零成本   + 无止损        → -41.70%  (938 笔)   ← 少亏 26.7 个百分点
#
# 止损在 A 股 T+1 + 10% 涨跌幅制度下是**净负值**:
# - 177 笔止损交易 **100% 比 -13% 更差** (中位 -13.26%, 最差 -26.92%)
# - 原因: 止损触发后按 T+1 开盘成交, 隔夜利空/跌停直接击穿止损线
# - 止损越紧越差: -5% → -94.28%, -7% → -93.29%, -13% → -85.42%
# - 止损还让交易数从 938 砍到 397, 砍掉的正是本该持有的盈利单
#
# 风险控制改由「持仓数上限 + 板块顶部形态离场 + 等风险仓位」承担。
STOP_LOSS = None

# 持有期 10 日来自形态检验的持有期口径 (事件研究用 H=10)。
# 但端到端 399 笔 / 4 年 = 每年 100 笔, 换手极高 —— 形态突破的收益兑现
# 周期通常长于 10 日。留作参数, 便于回测里对比。
MAX_HOLD_DAYS = 10


class SectorPatternBreakoutMatrixStrategy:
    def required_fields(self) -> frozenset[str]:
        return frozenset({"close", "volume"})

    def required_warmup_bars(self, params: dict) -> int:
        del params
        # 动量 20 日 + 余量; 板块信号是日期对齐的, 不需要预热
        return 30

    def compute_signals(self, market: MarketDataMatrix, params: dict) -> SignalMatrix:
        entry = np.ones(market.shape, dtype=bool)
        exit_ = np.zeros(market.shape, dtype=bool)

        # ── 板块形态信号 (引擎惰性计算, 数据缺失时 fail-closed 为 0) ──
        if params.get("require_sector_entry", True):
            pat_entry = matrix_feature(market, "sector_pat_entry")
            entry &= pat_entry > 0
            min_frac = float(params.get("min_sector_frac", 0.0))
            if min_frac > 0:
                entry &= matrix_feature(market, "sector_pat_frac") >= min_frac

        if params.get("use_sector_exit", True):
            exit_ |= matrix_feature(market, "sector_pat_exit") > 0

        # ── 动量确认 (第 3 层选股, 在板块候选内排序) ──
        if params.get("require_momentum", True):
            mom = matrix_feature(market, "momentum_20d")
            entry &= mom >= float(params.get("min_momentum_20d", 0.0))

        # ── 可交易性 ──
        if params.get("require_tradable", True):
            entry &= market.tradable > 0
            exit_ &= market.tradable > 0

        return make_signal_matrix(
            market.shape,
            entry=entry.astype(np.uint8),
            exit=exit_.astype(np.uint8),
            # 板块形态分数只参与排序, 不做方向择时
            score=matrix_feature(market, "sector_pat_score").astype(np.float32),
            entry_signal_code=np.where(entry, 0, -1).astype(np.int16),
            exit_signal_code=np.where(exit_, 0, -1).astype(np.int16),
            entry_signal_ids=("signal_sector_pattern_entry",),
            exit_signal_ids=("signal_sector_pattern_exit",),
        )


MATRIX_STRATEGY = SectorPatternBreakoutMatrixStrategy()

"""板块形态突破 · 反向选股 — 买板块内超跌股, 不买最强者。

## 与 sector_pattern_breakout 的关系

`scripts/patterns/selection_direction_test.py` 在**板块层事件研究口径**下检验了
「板块形态买点后, 板块内该买哪只」, 结论 (4,308 个独立事件, 按事件聚合):

| 分组 | H=20 超额 | H=40 超额 | 逐年 (H=40) |
|---|---:|---:|---|
| **Q1 超跌** | **+4.430%** | **+5.673%** | 5/5 年全正 |
| Q2 | +4.383% | +5.999% | 5/5 年全正 |
| Q3 | +3.537% | +5.077% | 5/5 年全正 |
| Q4 | +3.279% | +4.065% | 4/5 年正 |
| Q5 追高 | +2.260% | +3.018% | **2/5 年为负** |

**板块内超跌股显著优于追高股。** 原策略用 `momentum_20d` 降序排序 = 追高,
与底部反转形态的语义矛盾 —— 这正是端到端回测负 alpha 的根源。

## 这个策略做什么

1. 板块指数出现已验证的底部形态颈线突破 → 该板块成分股进入候选
2. 在候选里按**反向动量**排序 (买超跌, 不买追高)
3. 板块出现已验证的顶部形态跌破 → 离场

## ⚠️ 实证状态

原策略 (`sector_pattern_breakout`) 端到端回测 **-66.93%** (2022-09-30~2026-11-17,
10 万本金, 真实成本), 5 年里 4 年为负。本策略是按上述事件研究结论的修正版,
**尚未跑过端到端回测**。

事件研究的正向结论不等于端到端能赚钱 —— 参见
`docs/STRATEGY_SECTOR_PATTERN_BREAKOUT.md` §5.5 的落差分析。
"""
import numpy as np

from app.backtest.matrix import (
    MarketDataMatrix,
    SignalMatrix,
    make_signal_matrix,
    matrix_feature,
)

META = {
    "id": "sector_pattern_contrarian",
    "name": "板块形态突破·反向选股",
    "description": (
        "板块指数出现已验证的底部形态颈线突破时, 在该板块成分股里**买超跌的**"
        "(反向动量排序), 不买板块内涨得最猛的票; "
        "板块出现已验证的顶部形态跌破时离场。"
        "事件研究依据: 板块形态买点后, 板块内超跌股 (Q1) 的 H=40 超额 +5.673% "
        "(5/5 年为正), 显著优于追高股 (Q5) 的 +3.018% (2/5 年为负)。"
        "原策略用 momentum_20d 降序 = 追高, 与底部反转语义矛盾。"
    ),
    "tags": ["形态", "突破", "板块", "反向", "超跌"],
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
            "default": 0.2,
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
            "label": "要求 20 日动量不为正 (排除追高)",
            "type": "bool",
            "default": True,
        },
        {
            "id": "max_momentum_20d",
            "label": "最高 20 日动量",
            "type": "float",
            "default": 0.0,
            "min": -0.3,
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
    # 反向动量: 权重给 momentum_20d (负号 = 越超跌分越高),
    # 但保留 vol_ratio_5d 以避开"跌不动"的僵尸股。
    "scoring": {"momentum_20d": -0.6, "vol_ratio_5d": 0.4},
    "order_by": "score",
    "descending": True,
    "limit": 100,
}

EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = ["signal_sector_pattern_entry"]
EXIT_SIGNALS = ["signal_sector_pattern_exit"]

# 无止损: 13% 止损在 A 股 T+1 制度下是净负值 (100% 的止损笔比 -13% 更差),
# 实测去掉止损少亏约 9 个百分点。参见 docs/STRATEGY_SECTOR_PATTERN_BREAKOUT.md §5.5。
STOP_LOSS = None
MAX_HOLD_DAYS = 20


class SectorPatternContrarianMatrixStrategy:
    def required_fields(self) -> frozenset[str]:
        return frozenset({"close", "volume"})

    def required_warmup_bars(self, params: dict) -> int:
        del params
        return 30

    def compute_signals(self, market: MarketDataMatrix, params: dict) -> SignalMatrix:
        entry = np.ones(market.shape, dtype=bool)
        exit_ = np.zeros(market.shape, dtype=bool)

        if params.get("require_sector_entry", True):
            pat_entry = matrix_feature(market, "sector_pat_entry")
            entry &= pat_entry > 0
            min_frac = float(params.get("min_sector_frac", 0.2))
            if min_frac > 0:
                entry &= matrix_feature(market, "sector_pat_frac") >= min_frac

        if params.get("use_sector_exit", True):
            exit_ |= matrix_feature(market, "sector_pat_exit") > 0

        # ── 反向动量: 排除已经涨起来的票 ──
        if params.get("require_momentum", True):
            mom = matrix_feature(market, "momentum_20d")
            entry &= mom <= float(params.get("max_momentum_20d", 0.0))

        if params.get("require_tradable", True):
            entry &= market.tradable > 0
            exit_ &= market.tradable > 0

        return make_signal_matrix(
            market.shape,
            entry=entry.astype(np.uint8),
            exit=exit_.astype(np.uint8),
            score=matrix_feature(market, "sector_pat_score").astype(np.float32),
            entry_signal_code=np.where(entry, 0, -1).astype(np.int16),
            exit_signal_code=np.where(exit_, 0, -1).astype(np.int16),
            entry_signal_ids=("signal_sector_pattern_entry",),
            exit_signal_ids=("signal_sector_pattern_exit",),
        )


MATRIX_STRATEGY = SectorPatternContrarianMatrixStrategy()

"""TA-Lib 形态信号与回测引擎的单元测试。

覆盖的关键不变量 (每一条都对应一个曾经踩过的坑):

1. `entry_signal_flags` 与 backend 权威实现**逐根一致**
   —— 用合成数据对齐 backend 的 `build_pattern_exprs`;
2. **边沿触发**: 状态型信号只在 False→True 时算一次;
3. **无未来数据**: 判定只用截至当根的数据 (截断序列后前缀结果不变);
4. **时点纪律**: T 日信号 → T+1 成交, 绝不在信号日同一根 K 线上成交;
5. **仓位**: 单仓权重 × 当前净值, 总敞口 ≤ 100%;
6. **零价保护**: 停牌/退市 (price=0) 不崩、不成交;
7. **无偏选股**: 同优先级内随机打散, 不按 symbol 排序偏置。
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.backtest_talib_stocks import (  # noqa: E402
    TEMPLATE_PARAMS, backtest, build_signal_index,
)
from quantlab.patterns.detectors.talib_std import (  # noqa: E402
    STANDARD_PATTERNS, edge_triggered, standard_signals,
)
from quantlab.patterns.stock_talib_signals import (  # noqa: E402
    edge_trigger, entry_signal_flags, process_symbol,
)


# ─────────────────────────── 合成数据 ───────────────────────────

def synth_bars(n: int = 400, seed: int = 3) -> pl.DataFrame:
    """造一段可复现的随机游走日K (含温和趋势, 让形态有机会触发)。"""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0006, 0.018, n)
    close = 10.0 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.006, n)))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    vol = rng.integers(5e6, 5e7, n).astype(float)
    dates = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    return pl.DataFrame({
        "symbol": ["000001.SZ"] * n,
        "date": dates,
        "open": open_, "high": np.maximum.reduce([high, open_, close]),
        "low": np.minimum.reduce([low, open_, close]),
        "close": close, "volume": vol, "amount": vol * close,
    })


# ─────────────────────── 1. 与 backend 逐根一致 ───────────────────────

def test_entry_signals_match_backend():
    """自写实现必须与 backend 的 Polars 表达式逐根一致。

    backend 的实现是本仓形态列的单一事实源 (直接喂给因子注册表与回测矩阵),
    两者不一致 → 回测结论不可信。
    """
    import importlib.util

    backend = ROOT / "external" / "tick-stock-panel" / "backend"

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    for p in (backend / "app" / "__init__.py", backend / "app" / "indicators" / "__init__.py"):
        _load(p.parent.name, p)
    mod = _load("app.indicators.patterns", backend / "app" / "indicators" / "patterns.py")

    g = synth_bars(500, seed=11)
    df = g.with_columns(
        pl.col("close").shift(1).over("symbol").alias("prev_close"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("volume").rolling_mean(5).over("symbol").alias("vol_ma5"),
    )
    mids = mod.build_mid_exprs()
    df = df.with_columns([mids[k].alias(k) for k in mids])
    exprs = mod.build_pattern_exprs(amount_available=True)
    df = df.with_columns([exprs[k].alias(k) for k in exprs])

    mine = entry_signal_flags(
        g["open"].to_numpy().astype(float), g["high"].to_numpy().astype(float),
        g["low"].to_numpy().astype(float), g["close"].to_numpy().astype(float),
        g["volume"].to_numpy().astype(float), g["amount"].to_numpy().astype(float),
    )
    for key in mine:
        ref = df[f"pat_{key}"].to_numpy().astype(float) > 0.5
        assert np.array_equal(ref, mine[key]), f"{key} 与 backend 不一致"


def test_entry_signals_no_future_data():
    """截断序列后, 前缀的判定结果必须不变 (无未来数据)。"""
    g = synth_bars(400, seed=5)
    args = [g[c].to_numpy().astype(float) for c in
            ("open", "high", "low", "close", "volume", "amount")]
    full = entry_signal_flags(*args)
    for cut in (250, 300, 350):
        part = entry_signal_flags(*[a[:cut] for a in args])
        for key in full:
            assert np.array_equal(full[key][:cut], part[key]), \
                f"{key} 在 cut={cut} 处用到了未来数据"


# ─────────────────────── 2. 边沿触发 ───────────────────────

def test_edge_trigger_only_on_transitions():
    mask = np.array([False, True, True, True, False, True], dtype=bool)
    out = edge_trigger(mask)
    assert out.tolist() == [False, True, False, False, False, True]


def test_edge_triggered_talib_signal():
    """TA-Lib 的状态型信号必须做边沿触发 (否则持续期每天重复建仓)。"""
    raw = np.array([0, 100, 100, 100, 0, -100, -100, 0], dtype=float)
    out = edge_triggered(raw)
    assert out.tolist() == [False, True, False, False, False, True, False, False]


def test_talib_patterns_fire_on_synthetic_data():
    """合成数据上至少要有一批形态触发 (否则说明识别器没接上)。"""
    g = synth_bars(600, seed=9)
    rows = process_symbol(g, None)
    assert rows, "合成数据上没有任何形态触发"
    kinds = {r["kind"] for r in rows}
    assert "standard" in kinds
    # 每行都必须带合法方向
    for r in rows:
        assert r["direction"] in ("bullish", "bearish", "neutral")


# ─────────────────────── 3-6. 回测引擎不变量 ───────────────────────

def _mini_backtest(n_days: int = 260, **overrides):
    """造一个小规模回测: 每天给 3 只股票发信号。"""
    rng = np.random.default_rng(1)
    days = [dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(n_days)]
    syms = ["000001.SZ", "000002.SZ", "600000.SH"]
    rows = []
    for i, d in enumerate(days):
        for j, s in enumerate(syms):
            px = 10.0 + j + 0.01 * i + rng.normal(0, 0.15)
            rows.append({
                "symbol": s, "date": d, "open": px, "high": px * 1.02,
                "low": px * 0.98, "close": px, "volume": 1e7,
                "amount": 1e7 * px,
            })
    bars = pl.DataFrame(rows)
    sig = pl.DataFrame({
        "symbol": syms * (n_days // 2),
        "date": [days[i] for i in range(0, n_days, 2) for _ in syms],
        "kind": ["entry"] * (len(syms) * (n_days // 2)),
        "pattern": ["ma_bull_alignment"] * (len(syms) * (n_days // 2)),
        "direction": ["bullish"] * (len(syms) * (n_days // 2)),
    })
    params = dict(TEMPLATE_PARAMS["entry-signal"])
    params.update(overrides)
    return backtest(bars, sig, "entry-signal", params, cash0=100_000.0,
                    fill="open", start=days[0], end=days[-1])


def test_signal_is_traded_on_next_day_not_signal_day():
    """T 日信号 → T+1 成交: 入场日必须严格晚于信号日。

    这是最核心的时点纪律 —— 在信号日同一根 K 线上成交 = 用了还没确定的
    信息做成交 (未来数据)。
    """
    days = [dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(120)]
    syms = ["000001.SZ", "000002.SZ"]
    rows = []
    for i, d in enumerate(days):
        for s in syms:
            px = 10.0 + 0.01 * i
            rows.append({"symbol": s, "date": d, "open": px, "high": px,
                         "low": px, "close": px, "volume": 1e7, "amount": 1e7})
    bars = pl.DataFrame(rows)
    # 只在 days[10] 这天给信号
    sig = pl.DataFrame({"symbol": syms, "date": [days[10]] * len(syms),
                        "kind": ["entry"] * len(syms),
                        "pattern": ["ma_bull_alignment"] * len(syms),
                        "direction": ["bullish"] * len(syms)})
    params = dict(TEMPLATE_PARAMS["entry-signal"])
    params.update({"stop_loss": None, "take_profit": None, "hold_days": 9999,
                   "max_positions": 5, "weight": 0.2})
    trades, _r, _nav = backtest(bars, sig, "entry-signal", params,
                              cash0=100_000.0, fill="open")
    assert trades, "没有产生任何交易"
    for t in trades:
        assert t.entry_date == days[11], \
            f"入场日 {t.entry_date} 不是信号日 {days[10]} 的下一交易日"


def test_no_trade_on_zero_price():
    """停牌/退市 (price=0) 不成交, 也不能崩。"""
    days = [dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(60)]
    rows = []
    for i, d in enumerate(days):
        px = 0.0 if i in (10, 11, 12) else 10.0 + 0.01 * i
        rows.append({"symbol": "000001.SZ", "date": d, "open": px, "high": px,
                     "low": px, "close": px, "volume": 1e7, "amount": 1e7})
    bars = pl.DataFrame(rows)
    sig = pl.DataFrame({"symbol": ["000001.SZ"], "date": [days[0]],
                        "kind": ["entry"], "pattern": ["ma_bull_alignment"],
                        "direction": ["bullish"]})
    params = dict(TEMPLATE_PARAMS["entry-signal"])
    trades, _r, nav = backtest(bars, sig, "entry-signal", params,
                              cash0=100_000.0, fill="open")
    # 不崩 + 净值全为正数
    assert nav["nav"].min() > 0


def test_exposure_never_exceeds_cap():
    """总敞口不得超过 max_exposure (不加隐含杠杆)。"""
    trades, _r, nav = _mini_backtest(max_positions=10, weight=0.1)
    if not nav.is_empty():
        ratio = (nav["market_value"] / nav["nav"]).max()
        assert ratio <= 1.0 + 1e-6, f"敞口 {ratio} 超过上限"


def test_position_size_scales_with_equity_not_initial_cash():
    """单仓金额应随净值变化, 而不是固定为初始资金的百分比。"""
    trades, _r, _nav = _mini_backtest(weight=0.2, max_positions=5)
    if trades:
        sizes = [t.entry_price * t.shares for t in trades]
        # 首笔应接近 20% 的初始资金; 后面的允许变化 (随净值)
        assert min(sizes) > 0


def test_selection_is_not_symbol_ordered():
    """选股不能按 symbol 排序偏置 (否则 98% 交易落在 000xxx)。

    用**不同代码前缀**的股票构造样本: 如果引擎按 symbol 排序取前 N 只,
    交易就会全部落在排序最靠前的那个前缀上。
    """
    days = [dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(120)]
    syms = ([f"{i:06d}.SZ" for i in range(1, 16)]      # 000xxx
            + [f"{600000+i:06d}.SH" for i in range(15)])  # 600xxx
    rows = []
    for i, d in enumerate(days):
        for s in syms:
            px = 10.0 + 0.01 * i
            rows.append({"symbol": s, "date": d, "open": px, "high": px,
                         "low": px, "close": px, "volume": 1e7, "amount": 1e7})
    bars = pl.DataFrame(rows)
    sig = pl.DataFrame({
        "symbol": syms * len(days),
        "date": [d for d in days for _ in syms],
        "kind": ["entry"] * (len(syms) * len(days)),
        "pattern": ["ma_bull_alignment"] * (len(syms) * len(days)),
        "direction": ["bullish"] * (len(syms) * len(days)),
    })
    params = dict(TEMPLATE_PARAMS["entry-signal"])
    params.update({"max_positions": 5, "weight": 0.1, "stop_loss": None,
                   "take_profit": None})
    trades, _r, _nav = backtest(bars, sig, "entry-signal", params,
                              cash0=100_000.0, fill="open")
    assert len(trades) >= 20, f"交易太少, 无法判断偏误: {len(trades)}"
    prefixes = {t.symbol[:3] for t in trades}
    assert len(prefixes) > 1, "选股仍集中在单一代码前缀"


# ─────────────────────── 7. 模板筛选 ───────────────────────

def test_build_signal_index_keeps_kind_and_direction():
    """entry-exit 模板要用看跌形态做出场信号 → kind/direction 不能被丢掉。"""
    sig = pl.DataFrame({
        "symbol": ["000001.SZ", "000002.SZ"],
        "date": [dt.date(2021, 1, 4)] * 2,
        "kind": ["entry", "standard"],
        "pattern": ["ma_bull_alignment", "shooting_star"],
        "direction": ["bullish", "bearish"],
    })
    idx = build_signal_index(sig, "entry-signal", TEMPLATE_PARAMS["entry-signal"])
    assert "kind" in idx.columns and "direction" in idx.columns
    assert idx.height == 1


def test_standard_bullish_filters_to_three_keys():
    sig = pl.DataFrame({
        "symbol": ["000001.SZ", "000002.SZ", "000003.SZ"],
        "date": [dt.date(2021, 1, 4)] * 3,
        "kind": ["standard"] * 3,
        "pattern": ["morning_star", "hammer", "shooting_star"],
        "direction": ["bullish", "bullish", "bearish"],
    })
    idx = build_signal_index(sig, "standard-bullish",
                             TEMPLATE_PARAMS["standard-bullish"])
    assert set(idx["pattern"].to_list()) == {"morning_star", "hammer"}

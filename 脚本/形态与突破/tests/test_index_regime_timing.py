#!/usr/bin/env python3
"""指数状态择时 (ETF 载体) 关键不变量测试。

重点保护两件事:
  1. **无未来数据** —— T 日判定的仓位只能在 T+1 及以后生效。
  2. **数值健壮** —— 首行 shift 产生的 null 不得污染整条净值 (曾经的真 bug)。
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns import index_regime_timing as irt  # noqa: E402
from quantlab.tools.market_regime import POS_CAP  # noqa: E402


def _mk(n: int = 300, seed: int = 7) -> pl.DataFrame:
    """构造一个小的指数 + 状态序列 (含若干状态切换)。"""
    rng = np.random.default_rng(seed)
    px = 100 * np.cumprod(1 + rng.normal(0.0005, 0.015, n))
    states = [irt.S_PREPARE] * n
    for i in range(0, n, 10):
        end = min(i + 10, n)
        states[i:end] = [irt.S_TREND if i % 20 == 0 else irt.S_DOWN] * (end - i)
    dates = [datetime(2015, 1, 1) + timedelta(days=i) for i in range(n)]
    df = pl.DataFrame({
        "date": dates,
        "open": px,
        "close": px,
        "state": states,
    })
    return df.with_columns(pl.col("date").cast(pl.Date))


def test_build_positions_has_no_lookahead():
    """T 日的 state 不得影响 T 日的持仓。"""
    idx = _mk(50)
    reg = idx.select(["date", "state"])
    df = irt.build_positions(reg, idx.select(["date", "open", "close"]))
    # 手动验证: pos[i] 应等于 state[i-1] 的目标仓位
    caps = POS_CAP
    for i in range(1, df.height):
        expect = caps.get(df["state"][i - 1], 0.5)
        assert df["pos"][i] == pytest.approx(expect), f"第 {i} 行仓位用了当日或更晚的信息"


def test_build_positions_no_null():
    """首行必须有兜底仓位 —— 否则 null 会污染整条净值。"""
    idx = _mk(50)
    reg = idx.select(["date", "state"])
    df = irt.build_positions(reg, idx.select(["date", "open", "close"]))
    assert df["pos"].null_count() == 0
    assert df["pos"].is_nan().sum() == 0


def test_backtest_nav_finite():
    """净值序列不得出现 NaN/Inf。"""
    idx = _mk(300)
    reg = idx.select(["date", "state"])
    df = irt.build_positions(reg, idx.select(["date", "open", "close"]))
    r = irt.backtest(df)
    assert np.isfinite(r["nav"]).all()
    assert np.isfinite(r["nav_bh"]).all()
    assert np.isfinite(r["strat"]).all()
    assert r["nav"][-1] > 0


def test_backtest_zero_position_equals_cash():
    """全程空仓 → 净值恒为 1 (只有极小的初始建仓成本)。"""
    idx = _mk(200)
    reg = idx.select(["date", "state"])
    df = irt.build_positions(reg, idx.select(["date", "open", "close"]),
                             cap_map={s: 0.0 for s in POS_CAP})
    r = irt.backtest(df, cost=0.0)
    assert r["nav"][-1] == pytest.approx(1.0, abs=1e-9)


def test_backtest_full_position_equals_buy_hold():
    """全程满仓 → 净值应等于买入持有 (零成本时)。"""
    idx = _mk(200)
    reg = idx.select(["date", "state"])
    df = irt.build_positions(reg, idx.select(["date", "open", "close"]),
                             cap_map={s: 1.0 for s in POS_CAP})
    r = irt.backtest(df, cost=0.0)
    assert r["nav"][-1] == pytest.approx(r["nav_bh"][-1], rel=1e-9)


def test_metrics_sanity():
    idx = _mk(300)
    reg = idx.select(["date", "state"])
    df = irt.build_positions(reg, idx.select(["date", "open", "close"]))
    r = irt.backtest(df)
    m = irt.metrics(r["nav"], r["strat"])
    for k in ("cagr", "vol", "sharpe", "max_dd", "sortino", "calmar"):
        assert k in m
        assert np.isfinite(m[k]) or np.isnan(m[k])
    assert m["max_dd"] <= 0.0
    assert m["max_dd"] > -1.0


def test_remove_best_year_detects_dependency():
    """剔除最好年后均值塌缩 → 必须判为不通过。"""
    by_year = {"2006": 0.30, "2007": 0.25, "2008": -0.10,
               "2009": 0.02, "2010": -0.05, "2011": -0.03}
    res = irt.remove_best_year(by_year, "test")
    assert res["best_year"] == 2006
    assert res["mean_without_best"] < res["mean_all"]
    assert res["pass"] is False


def test_remove_best_year_passes_when_robust():
    by_year = {"2015": 0.05, "2016": 0.04, "2017": 0.06,
               "2018": 0.03, "2019": 0.05, "2020": 0.02}
    res = irt.remove_best_year(by_year, "test")
    assert res["pass"] is True
    assert res["keep_ratio"] >= 0.5


def test_beta_alpha_decomposition_identity():
    """alpha = mean(s) - beta*mean(b) 必须与 beta 定义自洽。"""
    rng = np.random.default_rng(3)
    b = rng.normal(0.001, 0.02, 500)
    pos = np.clip(rng.uniform(0.2, 0.9, 500), 0, 1)
    s = pos * b + rng.normal(0, 0.001, 500)
    df = pl.DataFrame({"pos": pos, "date": [pl.date(2015, 1, 1)] * 500})
    r = {"strat": s, "ret": b}
    ba = irt.beta_alpha(df, r)
    beta_manual = float(np.cov(s, b, ddof=1)[0, 1] / np.var(b, ddof=1))
    assert ba["beta_to_market"] == pytest.approx(beta_manual, rel=1e-9)
    assert ba["alpha_daily"] == pytest.approx(float(np.mean(s) - beta_manual * np.mean(b)))


def test_excess_stats_yearly_aggregation():
    """逐年超额按 (1+日超额) 连乘, 且年化 t 用聚合后的年序列。"""
    idx = _mk(400)
    reg = idx.select(["date", "state"])
    df = irt.build_positions(reg, idx.select(["date", "open", "close"]))
    r = irt.backtest(df)
    ex = irt.excess_stats(df, r)
    assert ex["n_years"] == len(set(df["date"].dt.year().to_list()))
    assert 0 <= ex["years_positive"] <= ex["n_years"]
    assert set(ex["by_year"].keys()) == set(df["date"].dt.year().to_list())

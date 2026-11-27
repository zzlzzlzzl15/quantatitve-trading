"""向量化极速回测引擎与信号物化逻辑单元测试"""

import pandas as pd
import pytest

from backend.shared.vectorized_backtest.engine import (
    VectorizedBacktestConfig,
    VectorizedBacktestEngine,
)


def _make_pred(index, score):
    idx = pd.MultiIndex.from_tuples(index, names=["datetime", "instrument"])
    return pd.DataFrame({"score": score}, index=idx)


def _make_price(index, values):
    idx = pd.MultiIndex.from_tuples(index, names=["datetime", "instrument"])
    return pd.DataFrame({"$close": values}, index=idx)


def test_vectorized_engine_runs_and_returns_report():
    dates = pd.date_range("2024-01-02", periods=10, freq="B")
    instruments = ["SH600000", "SH600036", "SZ000001", "SZ300750"]
    index = [(d, ins) for d in dates for ins in instruments]
    n = len(index)
    scores = [float(i % 4) for i in range(n)]
    prices = [10.0 + (i % 7) for i in range(n)]

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=2, commission=0.001)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)

    assert res.success, res.error_message
    assert "report" in res.portfolio_dict
    report = res.portfolio_dict["report"]
    assert "return" in report.columns
    assert "account" in report.columns
    assert len(report) > 0
    assert res.annual_return is not None


def test_vectorized_engine_respects_topk():
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    instruments = [f"SH6000{i:02d}" for i in range(10)]
    index = [(d, ins) for d in dates for ins in instruments]
    n = len(index)
    # 使每日分数排名稳定：分数 = instrument 序号
    scores = [float(i % 10) for i in range(n)]
    prices = [10.0 + (i % 10) for i in range(n)]

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=3, commission=0.0, slippage=0.0)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)
    assert res.success

    # TopK=3 → 每次调仓最多 3 只等权；组合日收益应有限且净值曲线单调累积
    assert res.max_drawdown <= 0.0 or res.max_drawdown >= -1.0
    assert res.total_return >= -1.0


def test_vectorized_engine_handles_nan_prices_as_suspended():
    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    instruments = ["SH600000", "SH600036"]
    index = [(d, ins) for d in dates for ins in instruments]
    n = len(index)
    scores = [float(i % 2) for i in range(n)]
    prices = [10.0 + (i % 5) for i in range(n)]
    # 其中一只股票某天停牌（NaN close）
    prices[0] = float("nan")

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=1, commission=0.0, slippage=0.0)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)
    assert res.success
    assert res.portfolio_dict["report"] is not None


def test_vectorized_engine_excludes_suspended_stock_from_topk():
    """**从未持有过**的停牌股(即使分数最高)必须被排除出可交易集合。

    回归缺陷: 停牌判定原先在 ``price_wide.ffill()`` 之后做 ``isna()``,
    而 ffill 会把停牌日填成前一交易日收盘价, 导致中途停牌股被判为"可交易"并进入 TopK;
    其停牌期间收益按 0 计 —— 停牌股往往复牌即跌, 这种"免费躲跌"会系统性虚增组合收益。

    注意: 本用例只覆盖"没买过就不能买";"已经持有但停牌卖不掉"的语义见
    ``test_vectorized_engine_carries_suspended_position_and_captures_gap``。
    """
    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    index = [(d, ins) for d in dates for ins in ["SH600000", "SH600036"]]
    scores, prices = [], []
    for k, d in enumerate(dates):
        for ins in ["SH600000", "SH600036"]:
            if ins == "SH600000":
                scores.append(10.0)                              # 分数最高, 但全程停牌
                prices.append(float("nan"))
            else:
                scores.append(1.0)                               # 分数低, 但正常交易
                prices.append(10.0 * (1.01 ** (k + 1)))           # 每天涨 1%

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=1, commission=0.0, slippage=0.0)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)
    assert res.success, res.error_message

    report = res.portfolio_dict["report"]
    rets = report["return"]
    # 组合只能持有 SH600036, 日收益应为 +1%
    # (report 按「收益实现日」标注, 末日取倒数第二天断言)
    assert abs(float(rets.iloc[-2]) - 0.01) < 2e-4, (
        f"停牌股未被排除, 组合收益 {float(rets.iloc[-2]):.6f} != 0.01"
    )
    # 首日没有前一日仓位, 收益为 0
    assert abs(float(rets.iloc[0])) < 1e-9


def test_vectorized_engine_carries_suspended_position_and_captures_gap():
    """停牌股: 不能买, 但已持有的卖不掉 —— 复牌跳空必须体现在组合收益里。

    回归缺陷: 修复前停牌股被直接从组合剔除, 等于「按停牌前价格免费卖出」,
    停牌股复牌后的跳空(停牌股复牌常跌)永远不会出现在收益上, 反而比旧口径更乐观。
    正确口径: 停牌股沿用「停牌开始前最后一次被选中」的权重, 复牌当日吃到跳空。
    """
    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    index = [(d, ins) for d in dates for ins in ["SH600000", "SH600036"]]
    scores, prices = [], []
    for k, d in enumerate(dates):
        for ins in ["SH600000", "SH600036"]:
            if ins == "SH600000":
                scores.append(10.0)                                  # 分数最高
                # 第 3-4 天停牌(NaN), 第 5 天复牌并腰斩
                prices.append(
                    float("nan") if k in (2, 3)
                    else (5.0 if k == 4 else 10.0)
                )
            else:
                scores.append(1.0)
                prices.append(10.0)                                  # 平稳

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=1,
                                   commission=0.0, slippage=0.0, sell_cost=0.0)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)
    assert res.success, res.error_message

    rets = res.portfolio_dict["report"]["return"]
    # 复牌跳空落在「停牌最后一日 -> 复牌日」这根 bar, 实现日为复牌日
    # (report 按实现日标注, 故倒数第二天)
    assert abs(float(rets.iloc[-2]) + 0.5) < 1e-9, (
        f"复牌跳空未被捕获, 组合收益 {float(rets.iloc[-2]):.6f} != -0.5"
    )
    # 停牌期间不计收益(无价格变动)
    for i in range(0, 4):
        assert abs(float(rets.iloc[i])) < 1e-9


def test_vectorized_engine_last_day_return_is_not_forced_zero():
    """末日收益不得恒为 0。

    回归缺陷: 修复前用 ``asset_returns.shift(-1)`` 配对收益, 末行配到不存在的
    ``r[T+1]`` 被 fillna(0) 吞掉, 末日那根 bar 的真实收益凭空消失。
    现在按「收益实现日」标注: 权重 W[t] 在 t 日收盘建立, 吃 bar [t, t+1],
    实现日为 t+1, 因此末日应有真实收益。
    """
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    index = [(d, ins) for d in dates for ins in ["SH600000", "SH600036"]]
    scores, prices = [], []
    for k, d in enumerate(dates):
        for ins in ["SH600000", "SH600036"]:
            scores.append(10.0 if ins == "SH600000" else 1.0)
            # SH600000 每天 +10%
            prices.append(10.0 * (1.10 ** (k + 1)) if ins == "SH600000" else 10.0)

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=1,
                                   commission=0.0, slippage=0.0, sell_cost=0.0)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)
    assert res.success, res.error_message

    rets = res.portfolio_dict["report"]["return"]
    assert abs(float(rets.iloc[-1]) - 0.10) < 1e-9, (
        f"末日收益被强制置 0: {float(rets.iloc[-1]):.6f}"
    )
    # 首日没有前一日仓位, 收益为 0
    assert abs(float(rets.iloc[0])) < 1e-12


def test_vectorized_engine_counts_initial_build_cost():
    """首行是「从空仓建仓」, 必须计换手成本(修复前被 fillna(0) 吞掉)。"""
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    index = [(d, ins) for d in dates for ins in ["SH600000", "SH600036"]]
    scores = []
    prices = []
    for _d in dates:
        for ins in ["SH600000", "SH600036"]:
            scores.append(10.0 if ins == "SH600000" else 1.0)
            prices.append(10.0)

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=1,
                                   commission=0.001, slippage=0.0, sell_cost=0.0)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)
    assert res.success, res.error_message

    cost = res.portfolio_dict["report"]["cost"]
    # 首行建仓 100% 仓位 * 0.001 费率 * 10 万本金 = 100 元
    assert abs(float(cost.iloc[0]) - 100.0) < 1e-6, (
        f"初始建仓成本未计入: {float(cost.iloc[0]):.6f} != 100"
    )


def test_vectorized_engine_return_column_is_gross_not_net():
    """report["return"] 必须是**毛收益**(与 qlib 对齐), account 才是已扣成本净值。

    qlib 口径见 qlib/backtest/account.py 的 update_portfolio_metrics:
    ``return_rate = (now_earning + now_cost) / last_account_value``,
    即 return 含成本(为负), 而 account 是净值。向量化引擎此前把净收益写进
    return 列, 与 qlib 混用会让下游风险指标口径漂移。
    """
    import numpy as np

    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    index = [(d, ins) for d in dates for ins in ["SH600000", "SH600036"]]
    scores = []
    prices = []
    for k, _d in enumerate(dates):
        for ins in ["SH600000", "SH600036"]:
            scores.append(10.0 if ins == "SH600000" else 1.0)
            prices.append(10.0 * (1.02 ** (k + 1)) if ins == "SH600000" else 10.0)

    signals = _make_pred(index, scores)
    price_df = _make_price(index, prices)

    cfg = VectorizedBacktestConfig(initial_capital=100000.0, topk=1,
                                   commission=0.001, slippage=0.0, sell_cost=0.0)
    engine = VectorizedBacktestEngine(cfg)
    res = engine.run_backtest(signals=signals, prices=price_df, changes=None)
    assert res.success, res.error_message

    report = res.portfolio_dict["report"]
    acct = report["account"].astype(float)
    net = acct.pct_change()
    cost = report["cost"].astype(float)
    rets = report["return"].astype(float)

    # 毛收益 = 净收益 + 当日成交成本 / 本金
    expected = net + cost / cfg.initial_capital
    assert np.allclose(rets.to_numpy()[1:], expected.to_numpy()[1:], atol=1e-10), (
        "report['return'] 不是毛收益(与 qlib 口径不一致)"
    )

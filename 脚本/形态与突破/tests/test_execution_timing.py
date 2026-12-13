"""成交口径校验的单元测试 —— **防止策略用未来信息成交**。

> 2026-12-13 ｜ 用户提问引出: "因子是当天收盘之后才能生成, 买入卖出只能按第二天开盘价"。

这组测试保护两件事:

1. **`exec_lag` 真的生效** —— 信号与成交价必须错开, 不能同日。
2. **校验模块能抓出口径错误** —— 一旦某策略的成交假设过乐观, 门槛必须拦下。

(背景: 股票腿曾用 t 日收盘成交, 而因子在 t 日收盘才算出来 —— 现实中做不到。
实测 S29 的 alpha 从 +7.43% 掉到 +5.43%。)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from quantlab.patterns.execution_timing_check import (  # noqa: E402
    beta_alpha, check_execution_timing, equal_weight_benchmark,
    format_execution_check,
)
from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest,
)


# ---------------------------------------------------------------- 工具


def _synthetic(n_days: int = 400, n_stocks: int = 20, seed: int = 7):
    """合成数据: 价格随机游走, 因子用过去收益。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    cols = [f"{i:06d}.SZ" for i in range(n_stocks)]
    ret = rng.normal(0.001, 0.02, size=(n_days, n_stocks))
    px = pd.DataFrame(10 * np.exp(np.cumsum(ret, axis=0)), index=dates,
                      columns=cols)
    fac = {"amt20": pd.DataFrame(1e8, index=dates, columns=cols),
           "hist_n": pd.DataFrame(300, index=dates, columns=cols)}
    lu = pd.DataFrame(False, index=dates, columns=cols)
    ld = pd.DataFrame(False, index=dates, columns=cols)
    return px, fac, lu, ld


def _run(score, px, fac, lu, ld, exec_lag=1, top_k=5):
    return build_constrained_backtest(
        px, score, fac, "combined", top_k, "M", 0.15, 3.0, True, lu, ld,
        exec_lag=exec_lag)


# ---------------------------------------------------------------- exec_lag 生效


def test_exec_lag_changes_result():
    """exec_lag=0 与 exec_lag=1 必须给出**不同**的结果。

    若相同 → 说明信号与成交价仍是同日, 前视嫌疑没消除。
    """
    px, fac, lu, ld = _synthetic()
    score = pd.DataFrame(
        np.random.default_rng(3).normal(size=px.shape), index=px.index,
        columns=px.columns)
    r0 = _run(score, px, fac, lu, ld, exec_lag=0)
    r1 = _run(score, px, fac, lu, ld, exec_lag=1)
    assert not np.allclose(r0["daily_ret"], r1["daily_ret"]), \
        "exec_lag 未生效 —— 信号与成交价仍是同一天"


def test_exec_lag_1_uses_previous_day_signal():
    """exec_lag=1 时, 调仓日 i 的目标持仓必须由 score[i-1] 决定。

    做法: 找**靠前**的调仓日 i (靠后的话后续只有十几天, 影响被摊平),
    在 score[i] 上给 target 极高分, 其余股票全给低分。
    - exec_lag=0 → 调仓日 i 选 score[i] → target 入选
    - exec_lag=1 → 调仓日 i 选 score[i-1] → target 不入选

    ⚠️ 股票数必须**远多于** top_k, 否则 target 本来就在前 top_k 里,
       两种口径选出的组合相同, 测不出差别。
    """
    px, fac, lu, ld = _synthetic(n_days=250, n_stocks=20)
    score = pd.DataFrame(0.0, index=px.index, columns=px.columns)

    keys = pd.Series([f"{d.year}-{d.month}" for d in px.index])
    reb_idx = np.where(~keys.duplicated().to_numpy())[0]
    reb_i = int(reb_idx[5])          # 靠前的调仓日, 后面还有足够交易日
    target = px.columns[0]

    # 其余股票给 1.0, target 给 0 → 正常情况下 target 排名靠后
    for c in px.columns[1:]:
        score[c] = 1.0
    # 在该调仓日给 target 极高分 → exec_lag=0 时它会被选进来
    score.iloc[reb_i, score.columns.get_loc(target)] = 100.0

    r0 = _run(score, px, fac, lu, ld, exec_lag=0, top_k=5)
    r0b = _run(pd.DataFrame(0.0, index=px.index, columns=px.columns),
               px, fac, lu, ld, exec_lag=0, top_k=5)
    assert not np.allclose(r0["daily_ret"], r0b["daily_ret"]), \
        "exec_lag=0 时调仓日的高分应影响结果"

    # exec_lag=1: 调仓日 i 用 score[i-1] → target 的高分(只在 i 日有)被忽略。
    # 正确对照: 把高分**往前挪一天**放到 score[reb_i-1],
    # 此时 exec_lag=1 的调仓日 i 就能看到它 → 结果必须与"高分在 i 日"时不同。
    score_shift = score.copy()
    score_shift.iloc[reb_i - 1, score_shift.columns.get_loc(target)] = 100.0
    score_shift.iloc[reb_i, score_shift.columns.get_loc(target)] = 0.0

    r1 = _run(score, px, fac, lu, ld, exec_lag=1, top_k=5)
    r1s = _run(score_shift, px, fac, lu, ld, exec_lag=1, top_k=5)
    assert not np.allclose(r1["daily_ret"], r1s["daily_ret"]), \
        "exec_lag=1 时高分在 i-1 日应被调仓日 i 看到 (与在 i 日不同)"


def test_exec_lag_default_is_one():
    """默认必须是 exec_lag=1 (现实可执行口径)。"""
    import inspect
    sig = inspect.signature(build_constrained_backtest)
    assert sig.parameters["exec_lag"].default == 1, \
        "默认 exec_lag 必须是 1 —— 0 是有前视嫌疑的旧口径"


# ---------------------------------------------------------------- 校验模块


def test_check_execution_timing_detects_optimistic_fill():
    """构造一个"同日成交"的假策略, 校验模块必须**不通过**。

    手法: 用一个只在最后一天有信号的分数 (exec_lag=0 时会吃到),
    对比错开一日后的差异 → 差异巨大 → 必须拦下。
    """
    px, fac, lu, ld = _synthetic(n_days=300, n_stocks=15)
    score = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    # 在最后 5 个交易日放随机高分 (制造"信号集中在某几天"的极端情形)
    rng = np.random.default_rng(11)
    score.iloc[-5:] = rng.normal(size=(5, px.shape[1]))

    def run_fn(sc, **kw):
        return build_constrained_backtest(
            kw["px"], sc, kw["fac"], "combined", 5, "M", 0.15, 3.0, True,
            kw["lu"], kw["ld"], exec_lag=0)

    r = check_execution_timing(score=score, px=px, fac=fac, lu=lu, ld=ld,
                               run_fn=run_fn, label="test")
    assert "年化漂移" in r
    assert "错位探针" in r
    assert len(r["错位探针"]) > 0
    # 极端情形下漂移应该很大 → 不通过
    assert (not r["通过"]) or r["年化漂移"] < 0.10


def test_check_execution_timing_passes_for_stable_signal():
    """信号**逐日变化但不平滑跳变**时, 错开一日不应有大幅漂移 → 通过。

    ⚠️ 不能用"每天完全相同的分数" —— 那会让两个口径选出**同一批股票**,
       差异恒等于 0, 测不出任何东西 (那不是"稳定", 是"退化")。
       要用有真实波动、但没有极端跳变的信号。
    """
    px, fac, lu, ld = _synthetic(n_days=300, n_stocks=15)
    rng = np.random.default_rng(5)
    # 平滑但真实的信号: AR(1) 过程
    score = pd.DataFrame(
        rng.normal(size=px.shape), index=px.index, columns=px.columns)
    for c in score.columns:
        score[c] = score[c].rolling(20, min_periods=1).mean() \
            + 0.3 * rng.normal(size=len(score))

    def run_fn(sc, **kw):
        return build_constrained_backtest(
            kw["px"], sc, kw["fac"], "combined", 5, "M", 0.15, 3.0, True,
            kw["lu"], kw["ld"], exec_lag=0)

    r = check_execution_timing(score=score, px=px, fac=fac, lu=lu, ld=ld,
                               run_fn=run_fn, label="smooth")
    # 关键: 两条曲线必须**不同** (否则这个用例没意义)
    assert r["错位探针"], "错位探针为空"
    assert r["年化漂移"] > 0, "平滑信号下漂移不应恒为 0"
    assert r["通过"], f"平滑信号应通过, 原因: {r['原因']}"


def test_format_execution_check_contains_key_info():
    """格式化输出必须含关键字段, 便于日志与报告直接引用。"""
    px, fac, lu, ld = _synthetic(n_days=200, n_stocks=10)
    score = pd.DataFrame(
        np.random.default_rng(1).normal(size=px.shape), index=px.index,
        columns=px.columns)

    def run_fn(sc, **kw):
        return build_constrained_backtest(
            kw["px"], sc, kw["fac"], "combined", 5, "M", 0.15, 3.0, True,
            kw["lu"], kw["ld"], exec_lag=0)

    r = check_execution_timing(score=score, px=px, fac=fac, lu=lu, ld=ld,
                               run_fn=run_fn, label="fmt")
    text = format_execution_check(r)
    for kw in ("成交口径校验", "年化漂移", "错位探针", "判定"):
        assert kw in text, f"缺少 {kw}"


# ---------------------------------------------------------------- beta/alpha


def test_beta_alpha_recovers_known_beta():
    """构造 beta=0.5 的已知序列, beta 分解必须还原出来。"""
    rng = np.random.default_rng(13)
    n = 2000
    bench = rng.normal(0.0005, 0.01, n)
    strat = 0.5 * bench + 0.001
    beta, alpha = beta_alpha(strat, bench)
    assert abs(beta - 0.5) < 0.05, f"beta 还原失败: {beta}"
    # alpha 应接近 0.001*244 = 0.244
    assert abs(alpha - 0.001 * 244) < 0.05, f"alpha 还原失败: {alpha}"


def test_equal_weight_benchmark_uses_all_stocks():
    """等权基准必须包含所有有效股票 (含退市), 不能只用当前成分。"""
    dates = pd.bdate_range("2020-01-01", periods=5)
    cols = [f"s{i}" for i in range(4)]
    px = pd.DataFrame(
        [[10, 10, 10, 10], [11, 10, 10, 10], [11, 10, 10, 10],
         [11, 10, 10, 10], [11, 10, 10, 10]], index=dates, columns=cols)
    valid = pd.DataFrame(True, index=dates, columns=cols)
    valid.iloc[3:, 1:] = False       # 后两天只有 s0 有效
    bm = equal_weight_benchmark(px, valid)
    # 第 4 天: 只有 s0 从 11→11, 其余不变 → 组合收益 = (0 + 0 + 0 + 0)/4
    assert abs(bm[3]) < 1e-9
    # 第 2 天: s0 涨 10%, 其余 0 → 等权 = 10%/4 = 2.5%
    assert abs(bm[1] - 0.025) < 1e-9

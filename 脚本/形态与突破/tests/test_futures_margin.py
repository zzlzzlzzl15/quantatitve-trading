"""期货保证金模型的单元测试。

覆盖的关键不变量 (每条都对应一个曾经踩过的坑):

1. **单位**: weight 是**净值占比**不是手数 —— 保证金 = |w| × 净值 × 保证金率。
   写错会让占用放大 1e4~1e5 倍, 把持仓压到接近 0。
2. **复权价**: 收益必须用 adj_close, 不能用原始价 (换月日会凭空跳空)。
3. **carry 单独计提**: 复权收益不含换月价差, 必须加回 carry。
4. **时点**: target[t] 在 t+1 成交, 吃 ret[t+1] (exec_lag=2 口径)。
5. **追保线真的会强平**: 权益率低于追保线时持仓必须被削减。
6. **保证金约束是硬的**: 占用不能超过上限。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.futures_margin import (  # noqa: E402
    MARGIN_RATES, MULTIPLIER, MarginConfig, load_carry, load_panel_close,
    load_panel_ret, simulate_with_margin,
)


def test_margin_rate_sane():
    """保证金率取值范围合理 (国内商品期货 5%~15%)。"""
    assert set(MARGIN_RATES.values()) == {0.08, 0.12, 0.15}
    for v in MARGIN_RATES.values():
        assert 0.05 <= v <= 0.20


def test_multiplier_table_covers_main_contracts():
    """乘数表必须覆盖主流品种, 且值正确 (抽查)。"""
    assert MULTIPLIER["RB"] == 10       # 螺纹钢 10 吨/手
    assert MULTIPLIER["AU"] == 1000     # 黄金 1000 克/手
    assert MULTIPLIER["IF"] == 300      # 股指期货 300 元/点
    assert MULTIPLIER["I"] == 100       # 铁矿石 100 吨/手
    assert MULTIPLIER["T"] == 10000     # 国债 10000 元面值/手


def test_adjusted_price_differs_from_raw():
    """复权价必须与原始价不同 (否则说明没做复权, 收益会失真)。"""
    raw = load_panel_close(adjusted=False)
    adj = load_panel_close(adjusted=True)
    common = [c for c in raw.columns if c in adj.columns]
    # 至少有一个品种的复权因子 != 1
    diff = (raw[common].tail(1).values != adj[common].tail(1).values).any()
    assert diff, "复权价与原始价完全相同 —— 复权没生效"


def test_returns_from_adjusted_price():
    """收益必须由复权价算出 (原始价会在换月日跳空)。"""
    adj = load_panel_close(adjusted=True)
    ret = load_panel_ret()
    common = [c for c in adj.columns if c in ret.columns][:5]
    manual = adj[common].pct_change().fillna(0.0)
    assert np.allclose(ret[common].values, manual.values, equal_nan=True)


def test_carry_is_nonempty():
    """carry 必须有数据 (否则换月价差会整个丢掉)。"""
    cd = load_carry()
    assert not cd.empty
    assert float(np.abs(cd.values).sum()) > 0


def _toy(weights, price, ret, carry=None, cols=("RB",), **cfg_kw):
    """构造一个小的玩具面板。

    weights/price/ret/carry 都是 (n_days, n_cols) 的 ndarray。
    """
    n = len(weights)
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    cols = list(cols)
    w = pd.DataFrame(weights, index=idx, columns=cols)
    px = pd.DataFrame(np.asarray(price).reshape(n, -1), index=idx, columns=cols)
    r = pd.DataFrame(np.asarray(ret).reshape(n, -1), index=idx, columns=cols)
    cd = None
    if carry is not None:
        cd = pd.DataFrame(np.asarray(carry).reshape(n, -1), index=idx, columns=cols)
    cfg = MarginConfig(**cfg_kw)
    return simulate_with_margin(w, r, px, cfg, carry=cd)


def test_simple_long_earns_return():
    """单品种满仓做多, 净值应按日收益复利。"""
    cols = ["RB"]
    w = np.zeros((10, 1))
    w[:, 0] = 1.0
    ret = np.zeros((10, 1))
    ret[1:, 0] = 0.01           # 每天 +1%
    price = np.full((10, 1), 4000.0)
    r = _toy(w, price, ret, margin_rate=0.12, max_usage=1.0, margin_call=0.5, margin_basis='mark')
    nav = r["nav"]
    # 净值应该从 1.0 涨到约 1.09 (9 天 × 1%)
    assert nav.iloc[-1] > 1.05, f"净值 {nav.iloc[-1]:.4f} 应显著上涨"
    assert nav.iloc[0] == 1.0


def test_equity_ratio_equals_inverse_of_leverage():
    """期货机制的关键性质: 权益率 = 1/(|w| × 保证金率), 与净值水平无关。

    因为占用 = |w| × 净值 × 保证金率, 权益率 = 净值/占用 = 1/(|w|×rate)。
    这意味着**单纯的浮亏不会触发追保** —— 占用和净值同步缩水。
    真正让账户出事的只有两种:
      1. 亏损超过已缴保证金 → 净值归零 (爆仓)
      2. 追保线被**其他因素**打破 (追加保证金失败)

    这条测试把这个机制固定下来, 防止以后有人用错的公式改坏模型。
    """
    cols = ["RB"]
    w = np.zeros((10, 1))
    w[:, 0] = 9.0
    ret = np.zeros((10, 1))
    ret[3:, 0] = -0.10          # 连续暴跌
    price = np.full((10, 1), 4000.0)
    r = _toy(w, price, ret, margin_rate=0.12, max_usage=5.0, margin_call=0.90, margin_basis='mark')
    eqr = r["eqratio"]
    finite = [x for x in eqr if x != float("inf")]
    # 权益率应保持在 1/(9×0.12) = 0.926 附近
    assert all(abs(x - 1.0 / (9.0 * 0.12)) < 0.02 for x in finite), \
        f"权益率 {finite[:3]} 不是 1/(|w|×rate)"


def test_bankruptcy_detected_when_loss_exceeds_margin():
    """亏损超过已缴保证金 → 净值归零 → 必须判定为爆仓。"""
    cols = ["RB"]
    w = np.zeros((10, 1))
    w[:, 0] = 9.0
    ret = np.zeros((10, 1))
    ret[2:, 0] = -0.30          # 单日 -30% × 9 倍杠杆 → 净值大幅缩水
    price = np.full((10, 1), 4000.0)
    r = _toy(w, price, ret, margin_rate=0.12, max_usage=5.0, margin_call=0.90, margin_basis='mark')
    assert r["nav"].iloc[-1] < 1.0
    # 净值连续归零 → 爆仓
    assert r["爆仓"] or r["nav"].iloc[-1] <= 1e-9


def test_margin_usage_never_exceeds_cap():
    """保证金占用不能超过设定上限。"""
    cols = ["RB"]
    w = np.zeros((20, 1))
    w[:, 0] = 3.0               # 故意超配
    ret = np.zeros((20, 1))
    price = np.full((20, 1), 4000.0)
    r = _toy(w, price, ret, margin_rate=0.12, max_usage=0.5, margin_call=0.5, margin_basis='mark')
    usage = r["usage"]
    # max_usage 的语义是"保证金占用 / 净值 ≤ max_usage" → 上限 = 0.5 × 净值
    # (净值在无波动时 = 1.0)
    assert float(usage.max()) <= 0.5 * 1.05, \
        f"保证金占用 {float(usage.max()):.4f} 超过上限 0.5"


def test_leverage_scales_return_linearly():
    """杠杆放大 2 倍 → 收益约 2 倍 (波动率目标在正常工作)。"""
    cols = ["RB"]
    w = np.zeros((60, 1))
    w[:, 0] = 1.0
    rng = np.random.default_rng(3)
    ret = rng.normal(0.0005, 0.01, (60, 1))
    price = np.full((60, 1), 4000.0)
    r1 = _toy(w, price, ret, leverage=1.0, margin_rate=0.12, max_usage=1.0,
              margin_call=0.5, margin_basis='mark')
    r2 = _toy(w, price, ret, leverage=2.0, margin_rate=0.12, max_usage=1.0,
              margin_call=0.5, margin_basis='mark')
    assert r2["年化"] > r1["年化"] * 1.5, "加杠杆后收益没有明显放大"
    # 夏普应基本不变
    assert abs(r2["夏普"] - r1["夏普"]) < 0.35, "加杠杆后夏普塌了"


def test_carry_is_added():
    """carry 必须被计入收益 (换月价差是真金白银)。"""
    cols = ["RB"]
    w = np.zeros((10, 1))
    w[:, 0] = 1.0
    ret = np.zeros((10, 1))
    price = np.full((10, 1), 4000.0)
    carry = np.full((10, 1), 0.001)
    r = _toy(w, price, ret, carry=carry, margin_rate=0.12, max_usage=1.0,
              margin_call=0.5)
    # 没有 carry 时净值应 ≈ 1.0
    r0 = _toy(w, price, ret, carry=None, margin_rate=0.12, max_usage=1.0,
              margin_call=0.5)
    assert r["nav"].iloc[-1] > r0["nav"].iloc[-1]
    assert r["nav"].iloc[-1] > 1.005


def test_entry_basis_margin_call_triggers_on_markdown():
    """entry 基准: 浮亏会真实压低权益率 → 触发追保减仓。

    这是实盘机制 (期货公司按建仓名义值收保证金, 浮亏要追加保证金)。
    与 mark 基准的对比说明: 盯市口径会**低估**浮亏带来的追加保证金压力。
    """
    cols = ["RB"]
    w = np.zeros((20, 1))
    w[:, 0] = 9.0
    ret = np.zeros((20, 1))
    ret[5:, 0] = -0.05          # 持续温和下跌 → 浮亏累积
    price = np.full((20, 1), 4000.0)
    r = _toy(w, price, ret, margin_rate=0.12, max_usage=5.0, margin_call=0.80,
             margin_basis="entry")
    forced = r["forced"]
    assert (forced < 0.999).any(), \
        "entry 基准下浮亏累积没有触发追保减仓"

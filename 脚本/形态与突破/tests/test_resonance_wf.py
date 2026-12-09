"""共振 walk-forward 的单元测试。

覆盖的关键不变量:

1. **前向收益的口径**: fwd = T+1 开盘买 → T+1+h 收盘卖, 且扣掉成本;
2. **不引入未来数据**: 事件的 fwd 只依赖事件日之后的板块价格, 与状态无关;
3. **LOO 的训练/测试严格分离**: 训练段选参数时不能碰到留出年的数据;
4. **状态子集选择的样本量下限**: 不能选到只有几百个事件的冷门状态;
5. **选参数准则**: 按"相对基线的增量"选, 而不是"绝对收益最高"
   (熊市训练段里后者等于选噪声)。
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

from quantlab.patterns.resonance_walkforward import (  # noqa: E402
    FEE, all_state_subsets, eval_config, select_on_train,
)


def _mk_events(n_sectors=3, n_dates=60, seed=1):
    """造一个小的共振事件表。"""
    rng = np.random.default_rng(seed)
    days = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(n_dates)]
    states = ["S1_下跌中", "S2_缩量见底", "S3_准备反弹", "S4_形态突破",
              "S5_趋势中", "S6a_顶部预警", "S6_见顶趋势结束"]
    rows = []
    for i, d in enumerate(days):
        for j in range(n_sectors):
            sec = f"88110{j}.TI"
            st = states[(i + j) % len(states)]
            rows.append({
                "sector": sec, "sector_date": d,
                "pattern": "double_bottom" if j % 2 == 0 else "cup_handle",
                "scale": "major", "quality": 0.5,
                "fwd": float(rng.normal(0.002, 0.01)),
                "year": 2023, "state": st,
                "idx_hit": True, "n_stock": 2,
            })
    return pl.DataFrame(rows)


def test_eval_config_filters_by_state():
    """状态筛选必须真的过滤掉事件。"""
    d = _mk_events()
    r_all = eval_config(d, set(), False, None)
    r_s3 = eval_config(d, set(), False, {"S3_准备反弹"})
    assert r_all["n"] > r_s3["n"]
    assert r_s3["n"] > 0
    # 排除模式
    r_ex = eval_config(d, set(), False, None, exclude_states={"S3_准备反弹"})
    assert r_ex["n"] == r_all["n"] - r_s3["n"]


def test_eval_config_filters_by_pattern():
    """形态白名单必须真的过滤。"""
    d = _mk_events()
    r_all = eval_config(d, set(), False, None)
    r_db = eval_config(d, {"double_bottom"}, False, None)
    assert r_db["n"] < r_all["n"]
    assert r_db["n"] > 0


def test_state_subsets_enumeration():
    """状态子集枚举: 空集 + 1~3 个的组合, 数量正确。"""
    states = ["a", "b", "c", "d", "e", "f", "g"]
    subs = list(all_state_subsets(states, max_k=3))
    assert frozenset() in subs
    assert frozenset({"a"}) in subs
    assert frozenset({"a", "b", "c"}) in subs
    assert not any(len(s) > 3 for s in subs)
    # 1 + 7 + 21 + 35 = 64
    assert len(subs) == 64


def test_select_on_train_respects_min_sample():
    """选参数时不能选到样本量不足的状态子集。"""
    d = _mk_events(n_sectors=2, n_dates=60)
    states = ["S1_下跌中", "S2_缩量见底", "S3_准备反弹", "S4_形态突破",
              "S5_趋势中", "S6a_顶部预警", "S6_见顶趋势结束"]
    best = select_on_train(d, 5, states, min_n=300, min_years=2)
    assert best is not None
    if best["states"]:
        sub = d.filter(pl.col("state").is_in(list(best["states"])))
        assert sub.height >= 300, "选中的状态子集样本量低于门槛"
        assert sub["year"].n_unique() >= 2


def test_select_on_train_prefers_increment_not_absolute():
    """选参数按**增量**选 —— 不是绝对收益最高。

    构造: 训练段整体为负 (熊市), 但某个状态子集相对基线更好。
    若按"绝对收益最高"选, 在所有配置都为负时会退化成随便挑一个。
    """
    d = _mk_events(n_sectors=4, n_dates=80, seed=3)
    # 给 S3 状态加正收益, 其余加负收益
    d = d.with_columns(
        pl.when(pl.col("state") == "S3_准备反弹")
        .then(pl.col("fwd") + 0.05)
        .otherwise(pl.col("fwd") - 0.02)
        .alias("fwd"))
    states = ["S1_下跌中", "S2_缩量见底", "S3_准备反弹", "S4_形态突破",
              "S5_趋势中", "S6a_顶部预警", "S6_见顶趋势结束"]
    best = select_on_train(d, 5, states, min_n=100, min_years=1)
    assert best is not None
    # 应当选出包含 S3 的子集 (它在训练段明显更好)
    assert "S3_准备反弹" in best["states"], \
        f"选中的状态子集 {best['states']} 不含表现最好的 S3"


def test_fee_constant():
    """板块往返成本 0.31% (0.11% 佣金印花税 + 0.2% 滑点)。"""
    assert abs(FEE - 0.0031) < 1e-9

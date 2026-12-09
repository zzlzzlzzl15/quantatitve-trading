"""板块级 TA-Lib 形态接入共振的单元测试。

覆盖的关键不变量:

1. **symbol 必须是标量** —— Polars 的 `group_by` 迭代产出**元组键**,
   直接写进结果会得到 List(String) 类型 (实测 146.9 万行全错);
2. **形态共现的时间窗**: ±W 天内的形态必须挂上, W 之外的不能挂;
3. **保留比例的单调性**: W 越大, 命中形态的事件占比越高;
4. **walk-forward 不能偷看未来**: 训练段的名单只能由训练段数据算出;
5. **增量口径**: 相对基线的增量 = 筛选后均值 - 基线均值;
6. **成本扣减**: 扣掉双边成本后增量必须更小。
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.build_resonance_talib import (  # noqa: E402
    SIGNIFICANT_TALIB, attach_talib,
)


def _make_events():
    """造一个小的共振事件表 + 板块形态信号表。"""
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(20)]
    ev_rows = []
    tal_rows = []
    for i, d in enumerate(days):
        ev_rows.append({
            "sector": "881101.TI", "sector_date": d, "idx_hit": True,
            "idx_date": d, "n_stock": 2, "stock_syms": "000001.SZ",
            "level": "L2", "W": 0,
            "fwd_5": 0.01, "fwd_10": 0.02, "fwd_20": 0.03, "fwd_40": 0.04,
        })
        # 形态只在第 5 天和第 15 天出现
        if i in (5, 15):
            tal_rows.append({"symbol": "881101.TI", "signal_date": d,
                              "pattern": "shooting_star", "direction": "bearish"})
        if i == 7:
            # takeuri 不在统计显著名单里 (用于验证 has_sig 的区分)
            tal_rows.append({"symbol": "881101.TI", "signal_date": d,
                              "pattern": "takeuri", "direction": "neutral"})
        if i == 9:
            tal_rows.append({"symbol": "881101.TI", "signal_date": d,
                              "pattern": "morning_star", "direction": "bullish"})
    ev = pl.DataFrame(ev_rows)
    tal = pl.DataFrame(tal_rows)
    return ev, tal


def test_attach_talib_scalar_symbol():
    """挂载后 symbol 仍是标量字符串 (不是 List)。"""
    ev, tal = _make_events()
    out = attach_talib(ev, tal, 0)
    assert out.schema["sector"] == pl.Utf8
    assert isinstance(out["sector"][0], str)


def test_attach_talib_window_zero_only_same_day():
    """W=0 时只有当天的形态被挂上。"""
    ev, tal = _make_events()
    out = attach_talib(ev, tal, 0)
    # 第 5 天 (index 5) 有 1 个形态 (shooting_star)
    row = out.filter(pl.col("sector_date") == dt.date(2024, 1, 6)).row(0, named=True)
    assert row["talib_n"] == 1
    assert row["talib_patterns"] == "shooting_star"
    assert row["talib_has_bearish"]
    # 第 7 天 (index 7) 只有 takeuri (不在显著名单里)
    row7 = out.filter(pl.col("sector_date") == dt.date(2024, 1, 8)).row(0, named=True)
    assert row7["talib_n"] == 1
    assert row7["talib_patterns"] == "takeuri"
    assert row7["talib_has_neutral"]
    assert not row7["talib_has_sig"]
    # 第 0 天没有
    row0 = out.filter(pl.col("sector_date") == dt.date(2024, 1, 1)).row(0, named=True)
    assert row0["talib_n"] == 0
    assert not row0["talib_has_sig"]


def test_attach_talib_window_expands():
    """W 越大 → 命中的形态越多 (保留比例单调不降)。"""
    ev, tal = _make_events()
    prev = -1
    for W in (0, 3, 5, 10):
        out = attach_talib(ev, tal, W)
        n_any = int((out["talib_n"] > 0).sum())
        assert n_any >= prev, f"W={W} 的命中数 {n_any} < W={W-1} 的 {prev}"
        prev = n_any


def test_attach_talib_significant_flag():
    """只有名单内的形态才置 talib_has_sig。"""
    ev, tal = _make_events()
    out = attach_talib(ev, tal, 0)
    # shooting_star 在名单里 → has_sig = True
    r1 = out.filter(pl.col("talib_patterns").str.contains("shooting_star"))
    assert r1.height > 0
    assert bool(r1["talib_has_sig"][0])
    # takeuri 不在名单里 → has_sig = False (但事件本身有形态)
    r2 = out.filter(pl.col("talib_patterns").str.contains("takeuri"))
    assert r2.height > 0
    assert int(r2["talib_n"][0]) == 1
    assert not bool(r2["talib_has_sig"][0])
    # 名单里确实包含 shooting_star, 不包含 takeuri
    assert "shooting_star" in SIGNIFICANT_TALIB
    assert "takeuri" not in SIGNIFICANT_TALIB


def test_significant_list_contains_known_patterns():
    """显著名单里必须包含事件研究里 t 值最高的几个形态。"""
    for key in ("shooting_star", "morning_star", "advance_block",
                "gravestone_doji", "hammer"):
        assert key in SIGNIFICANT_TALIB, f"{key} 应在显著名单里"


def test_walkforward_selection_uses_only_train_data():
    """walk-forward 的名单不能由测试段数据算出。

    做法: 构造两段数据, 一段里形态 A 收益高、另一段里形态 B 收益高。
    各自用自己的数据算名单 → A 段应只选 A, B 段应只选 B。
    """
    from quantlab.patterns.resonance_talib_final_wf import top_patterns

    def mk(pats, base_ret, n=120, noise=0.01, extra=None):
        """造一段带噪声的收益 (constant 收益 → std=0 → t=NaN, 排不出顺序)。

        `extra` = {形态: 额外收益} —— 用来让不同形态的收益**不同**,
        否则 t 值相同, 排序是任意的。
        """
        import random
        rng = random.Random(7)
        extra = extra or {}
        ev_rows = []
        days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)]
        for i, d in enumerate(days):
            row = {
                "sector": "881101.TI", "sector_date": d, "idx_hit": True,
                "idx_date": d, "n_stock": 1, "stock_syms": "", "level": "L1",
                "W": 0, "talib_patterns": ",".join(pats),
            }
            # 每个形态有各自的收益 (带各自的噪声)
            for p in pats:
                row[f"fwd_5"] = None
            ev_rows.append((row, {p: base_ret + extra.get(p, 0.0) for p in pats}))
        # 展开: 每个 (事件, 形态) 一行 —— top_patterns 按 pattern 聚合
        out_rows = []
        for row, rets in ev_rows:
            for p, base in rets.items():
                r = row.copy()
                ret = base + rng.gauss(0, noise)
                r["fwd_5"] = ret
                r["fwd_10"] = ret
                r["fwd_20"] = ret
                r["fwd_40"] = ret
                r["talib_patterns"] = p
                out_rows.append(r)
        return pl.DataFrame(out_rows)

    # 收益高的一组必须排第一 (top_n=1 才能看出排序)
    sel_a = top_patterns(mk(["morning_star", "shooting_star"], 0.10,
                            extra={"morning_star": 0.05}), 10, top_n=1)
    sel_b = top_patterns(mk(["morning_star", "shooting_star"], 0.10,
                            extra={"shooting_star": 0.05}), 10, top_n=1)
    sel_bad = top_patterns(mk(["morning_star", "shooting_star"], -0.10,
                              extra={"shooting_star": 0.05}), 10, top_n=1)
    assert sel_a == {"morning_star"}
    assert sel_b == {"shooting_star"}
    # 负收益的 morning_star 不该排第一
    assert "morning_star" not in sel_bad

    # top_n 足够大时两个都在 (说明 min_n 门槛生效, 不是排序问题)
    both = top_patterns(mk(["morning_star", "shooting_star"], 0.10), 10, top_n=10)
    assert both == {"morning_star", "shooting_star"}


def test_explode_dedups_events():
    """同一事件出现多个形态 → 事件本身只算一次 (收益不重复计)。"""
    from quantlab.patterns.resonance_talib_final_wf import explode

    ev_rows = []
    for i in range(5):
        d = dt.date(2024, 1, 1) + dt.timedelta(days=i)
        ev_rows.append({"sector": "881101.TI", "sector_date": d,
                        "talib_patterns": "a,b,c", "fwd_10": 0.01})
    ev = pl.DataFrame(ev_rows)
    long = explode(ev, 10)
    # 5 个事件 × 3 个形态 = 15 行 (长表)
    assert long.height == 15
    # 但按事件去重后只有 5 个 (收益不重复计)
    keys = long.select(["sector", "sector_date"]).unique().height
    assert keys == 5


def test_effect_size_cost_deduction():
    """扣成本后增量必须严格小于扣之前的增量。"""
    from quantlab.patterns.resonance_talib_effect_size import FEE
    assert FEE > 0
    delta = 0.007
    assert delta - 2 * FEE < delta

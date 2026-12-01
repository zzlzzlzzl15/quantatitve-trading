"""枢轴点引擎与几何工具的单元测试。

用**合成数据**构造已知形态, 断言:
  - 枢轴点位置/类型/确认延迟正确;
  - 几何工具在已知输入上的数值正确;
  - 确认延迟满足"不得早于 pivot_at + right"。

运行:
  .venv/bin/python -m pytest scripts/patterns/tests/ -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.patterns import geometry as G  # noqa: E402
from scripts.patterns.pivots import PIVOT_HIGH, PIVOT_LOW, find_pivots  # noqa: E402


def _series(closes: list[float], highs=None, lows=None) -> pl.DataFrame:
    from datetime import date, timedelta
    n = len(closes)
    highs = highs or closes
    lows = lows or closes
    start = date(2024, 1, 1)
    return pl.DataFrame({
        "symbol": ["X"] * n,
        "date": [start + timedelta(days=i) for i in range(n)],
        "open": closes,
        "high": highs,
        "low": lows,
        "close": closes,
    })


class TestPivots:
    def test_single_pivot_low(self):
        # V 形: 中间是最低点
        closes = [10, 9, 8, 5, 8, 9, 10]
        df = _series(closes)
        out = find_pivots(df, left=2, right=2)
        lows = out.filter(pl.col("pivot") == PIVOT_LOW)
        assert lows.height == 1
        row = lows.to_dicts()[0]
        assert row["pivot_at"] == 3, f"低点位置应为 3, 实际 {row['pivot_at']}"
        assert row["confirmed_at"] == 5, f"确认位置应为 3+2=5, 实际 {row['confirmed_at']}"

    def test_confirm_delay_never_early(self):
        """核心纪律: confirmed_at 必须 >= pivot_at + right (不得提前知道)。"""
        closes = [20, 19, 18, 17, 16, 15, 10, 5, 10, 15, 16, 17, 18, 19, 20, 21]
        df = _series(closes)
        for right in (1, 2, 3, 4):
            out = find_pivots(df, left=2, right=right)
            piv = out.filter(pl.col("pivot") != 0)
            assert len(piv) > 0, f"right={right} 应识别出枢轴点"
            assert len(piv.filter(pl.col("confirmed_at") < pl.col("pivot_at") + right)) == 0

    def test_no_pivot_at_boundary(self):
        """窗口不完整的行 (序列两端) 不应判为枢轴点。"""
        closes = [5, 6, 7, 8, 9]
        df = _series(closes)
        out = find_pivots(df, left=2, right=2)
        # 单调序列无枢轴点
        assert out.filter(pl.col("pivot") != 0).height == 0

    def test_two_pivots(self):
        # W 形: 两个低点 + 一个中间高点
        closes = [10, 8, 6, 8, 10, 8, 6, 8, 10]
        df = _series(closes)
        out = find_pivots(df, left=2, right=2)
        lows = out.filter(pl.col("pivot") == PIVOT_LOW).select("pivot_at").to_series().to_list()
        highs = out.filter(pl.col("pivot") == PIVOT_HIGH).select("pivot_at").to_series().to_list()
        assert 2 in lows, f"应识别出位置2的低点, 实际 {lows}"
        assert 4 in highs, f"应识别出位置4的高点, 实际 {highs}"
        assert 6 in lows, f"应识别出位置6的低点, 实际 {lows}"

    def test_multi_symbol_isolated(self):
        df = pl.concat([
            _series([10, 9, 8, 5, 8, 9, 10]).with_columns(pl.lit("A").alias("symbol")),
            _series([1, 2, 3, 9, 3, 2, 1]).with_columns(pl.lit("B").alias("symbol")),
        ], how="vertical_relaxed")
        out = find_pivots(df, left=2, right=2)
        a = out.filter(pl.col("symbol") == "A").filter(pl.col("pivot") != 0).height
        b = out.filter(pl.col("symbol") == "B").filter(pl.col("pivot") != 0).height
        assert a >= 1 and b >= 1, f"两组应各自识别出枢轴点: A={a}, B={b}"

    def test_pivot_strength_range(self):
        df = _series([10, 9, 8, 5, 8, 9, 10])
        out = find_pivots(df, left=2, right=2)
        s = out.filter(pl.col("pivot") != 0)["pivot_strength"].to_list()
        assert len(s) > 0
        assert all(0.0 <= v <= 1.0 for v in s)


class TestGeometry:
    def test_fit_line_perfect(self):
        ln = G.fit_line([0, 1, 2, 3], [1, 3, 5, 7])
        assert abs(ln.slope - 2.0) < 1e-9
        assert abs(ln.intercept - 1.0) < 1e-9
        assert ln.r2 > 0.999

    def test_fit_line_noisy(self):
        ln = G.fit_line([0, 1, 2, 3], [1, 2, 5, 6])
        assert 0.0 <= ln.r2 <= 1.0

    def test_line_from_points(self):
        ln = G.line_from_points((0, 10), (10, 20))
        assert abs(ln.slope - 1.0) < 1e-9
        assert abs(ln.at(5) - 15.0) < 1e-9

    def test_symmetry_ratio(self):
        assert abs(G.symmetry_ratio(10, 10, 10) - 1.0) < 1e-9
        assert G.symmetry_ratio(10, 20, 10) < 0.01
        assert 0 < G.symmetry_ratio(10, 11, 10) < 1

    def test_depth_pct(self):
        assert abs(G.depth_pct(100, 80) - 0.20) < 1e-9
        assert G.depth_pct(0, 10) == 0.0

    def test_arc_fit_u_shape(self):
        # 抛物线 y = x², U 形
        xs = list(range(-5, 6))
        ys = [x * x for x in xs]
        q = G.arc_fit_quality(xs, ys)
        assert q > 0.9, f"U 形拟合优度应 >0.9, 实际 {q}"

    def test_arc_fit_inverted_penalized(self):
        # 倒 U (∩ 形) 应被惩罚
        xs = list(range(-5, 6))
        ys = [-x * x for x in xs]
        q = G.arc_fit_quality(xs, ys)
        assert q < 0.5, f"倒U形优度应被惩罚, 实际 {q}"

    def test_volume_profile_shrinking_low(self):
        # 低位缩量、高位放量 → 高分
        prices = list(range(10))
        vols_good = [10, 9, 8, 12, 15, 18, 22, 26, 30, 34]
        vols_bad = [34, 30, 26, 22, 18, 15, 12, 9, 8, 10]
        assert G.volume_profile_score(vols_good, prices) > G.volume_profile_score(vols_bad, prices)

    def test_time_symmetry(self):
        assert abs(G.time_symmetry_ratio(10, 10) - 1.0) < 1e-9
        assert abs(G.time_symmetry_ratio(5, 10) - 0.5) < 1e-9

    def test_combine_quality(self):
        assert abs(G.combine_quality((1.0, 1.0), (0.0, 1.0)) - 0.5) < 1e-9
        assert G.combine_quality((2.0, 1.0)) <= 1.0

    def test_safe_div(self):
        assert G.safe_div(1, 0) == 0.0
        assert abs(G.safe_div(4, 2) - 2.0) < 1e-9

    def test_measured_move_target(self):
        assert abs(G.measured_move_target(10, 5, 5, 1.0) - 15.0) < 1e-9

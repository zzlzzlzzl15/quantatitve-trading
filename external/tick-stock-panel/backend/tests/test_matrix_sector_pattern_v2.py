"""v2 板块形态信号的惰性矩阵特征 (sector_pat_v2_*)。

v2 与 v1 **完全并行**: 读另一张信号表 (data/sector_pattern_signal_v2/),
用另一组特征名, 互不影响 (见 docs/PATTERN_V2_METHODOLOGY.md §七)。

覆盖:
- 正常对齐 (信号日原样等值对齐, 不 shift);
- **无未来数据** (信号日之前的所有行必须为 0);
- **与 v1 相互独立** (v1 表存在时 v2 特征仍全 0; 反之亦然);
- fail-closed (v2 表缺失 / 列缺失 / 坏 parquet → 全 0, 不抛异常);
- 分钟矩阵 → 全 0 (fail-closed)。
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from app.backtest.matrix import build_market_data_matrix, matrix_feature
from app.config import settings

SECTOR_A = "881101.TI"
SECTOR_B = "881102.TI"
SECTOR_C = "881103.TI"  # 只在成分表里, 信号表没有 (验证 frac 分母口径)
DATES = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH"]
COL_PINGAN = 0  # 000001.SZ
COL_WANKE = 1   # 000002.SZ
COL_PUDONG = 2  # 600000.SH

V2_FEATURES = ("sector_pat_v2_entry", "sector_pat_v2_exit",
               "sector_pat_v2_score", "sector_pat_v2_frac")

_SIGNAL_SCHEMA = {
    "sector": pl.String,
    "date": pl.Date,
    "pat_entry": pl.Int8,
    "pat_exit": pl.Int8,
    "pat_entry_raw": pl.Int8,
    "pat_exit_raw": pl.Int8,
    "pat_score": pl.Float32,
    "pattern": pl.String,
    "scale": pl.String,
}
_MEMBER_SCHEMA = {"sector": pl.String, "ticker": pl.String}


def _sig(sector: str, day: date, *, entry: int = 0, exit: int = 0, score: float = 0.0) -> dict:
    return {
        "sector": sector,
        "date": day,
        "pat_entry": entry,
        "pat_exit": exit,
        "pat_entry_raw": entry,
        "pat_exit_raw": exit,
        "pat_score": score,
        "pattern": "head_shoulder_bottom",
        "scale": "grand",
    }


def _write_v2_signal(root: Path, rows: list[dict]) -> Path:
    path = root / "sector_pattern_signal_v2"
    path.mkdir(parents=True, exist_ok=True)
    target = path / "part.parquet"
    pl.DataFrame(rows, schema=_SIGNAL_SCHEMA).write_parquet(target)
    return target


def _write_v1_signal(root: Path, rows: list[dict]) -> Path:
    path = root / "sector_pattern_signal"
    path.mkdir(parents=True, exist_ok=True)
    target = path / "part.parquet"
    pl.DataFrame(rows, schema=_SIGNAL_SCHEMA).write_parquet(target)
    return target


def _write_members(root: Path, rows: list[tuple[str, str]]) -> Path:
    path = root / "sector_constituents"
    path.mkdir(parents=True, exist_ok=True)
    target = path / "part.parquet"
    pl.DataFrame(
        {"sector": [sector for sector, _ in rows], "ticker": [ticker for _, ticker in rows]},
        schema=_MEMBER_SCHEMA,
    ).write_parquet(target)
    return target


def _market(symbols: list[str] | None = None, dates: list[date] | None = None):
    symbols = symbols or SYMBOLS
    dates = dates or DATES
    rows = []
    for day in dates:
        for index, symbol in enumerate(symbols):
            price = 10.0 + index
            rows.append({
                "symbol": symbol,
                "name": symbol,
                "date": day,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": 1000.0,
            })
    return build_market_data_matrix(pl.DataFrame(rows))


@pytest.fixture()
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    return tmp_path


# ---------------------------------------------------------------------------
# 正常对齐
# ---------------------------------------------------------------------------


def test_v2_entry_aligns_to_member_stock_on_signal_date(data_root: Path):
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, score=42.5)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    entry = matrix_feature(market, "sector_pat_v2_entry")
    assert entry.dtype == np.uint8
    assert entry.shape == market.shape == (len(DATES), len(SYMBOLS))
    assert entry[2, COL_PINGAN] == 1
    assert entry[:, COL_WANKE].sum() == 0
    assert entry[:, COL_PUDONG].sum() == 0
    assert entry.sum() == 1


def test_v2_frac_denominator_counts_all_member_sectors(data_root: Path):
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, score=42.5)])
    # 000001 同时属于 A、B、C, 但只有 A 有信号 ⇒ frac = 1/3
    _write_members(data_root, [(SECTOR_A, "000001"), (SECTOR_B, "000001"),
                               (SECTOR_C, "000001")])
    market = _market()

    frac = matrix_feature(market, "sector_pat_v2_frac")
    assert frac[2, COL_PINGAN] == pytest.approx(1 / 3, abs=1e-6)
    assert frac[2, COL_WANKE].sum() == 0


def test_v2_score_is_max_among_hit_sectors_only(data_root: Path):
    _write_v2_signal(data_root, [
        _sig(SECTOR_A, DATES[2], entry=1, score=10.0),
        _sig(SECTOR_B, DATES[2], entry=0, score=99.0),  # 非买点, 不该贡献分数
    ])
    _write_members(data_root, [(SECTOR_A, "000001"), (SECTOR_B, "000001")])
    market = _market()

    score = matrix_feature(market, "sector_pat_v2_score")
    assert score[2, COL_PINGAN] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 无未来数据
# ---------------------------------------------------------------------------


def test_v2_no_future_data_before_signal_date(data_root: Path):
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[3], entry=1, exit=1, score=77.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    for name in V2_FEATURES:
        values = matrix_feature(market, name)
        assert values[:3, :].sum() == 0, f"{name} 在信号日之前非零"
    assert matrix_feature(market, "sector_pat_v2_entry")[3, COL_PINGAN] == 1
    assert matrix_feature(market, "sector_pat_v2_score")[3, COL_PINGAN] == pytest.approx(77.0)


def test_v2_signal_after_matrix_range_never_leaks_backwards(data_root: Path):
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[3] + timedelta(days=30), entry=1)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    for name in V2_FEATURES:
        assert matrix_feature(market, name).sum() == 0


# ---------------------------------------------------------------------------
# 与 v1 相互独立
# ---------------------------------------------------------------------------


def test_v2_features_are_zero_when_only_v1_table_exists(data_root: Path):
    """只有 v1 信号表时, v2 特征必须全 0 (不能串味)。"""
    _write_v1_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, score=55.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_entry")[2, COL_PINGAN] == 1
    for name in V2_FEATURES:
        assert matrix_feature(market, name).sum() == 0, f"{name} 读到了 v1 的信号表"


def test_v1_features_are_zero_when_only_v2_table_exists(data_root: Path):
    """只有 v2 信号表时, v1 特征必须全 0。"""
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, score=55.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_v2_entry")[2, COL_PINGAN] == 1
    for name in ("sector_pat_entry", "sector_pat_exit",
                 "sector_pat_score", "sector_pat_frac"):
        assert matrix_feature(market, name).sum() == 0, f"{name} 读到了 v2 的信号表"


def test_v1_and_v2_can_coexist(data_root: Path):
    _write_v1_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=11.0)])
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, score=22.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_entry")[1, COL_PINGAN] == 1
    assert matrix_feature(market, "sector_pat_v2_entry")[2, COL_PINGAN] == 1
    assert matrix_feature(market, "sector_pat_score")[1, COL_PINGAN] == pytest.approx(11.0)
    assert matrix_feature(market, "sector_pat_v2_score")[2, COL_PINGAN] == pytest.approx(22.0)


# ---------------------------------------------------------------------------
# fail-closed
# ---------------------------------------------------------------------------


def test_v2_missing_table_returns_zeros(data_root: Path):
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    for name in V2_FEATURES:
        values = matrix_feature(market, name)
        assert values.sum() == 0
        assert values.shape == market.shape


def test_v2_missing_members_returns_zeros(data_root: Path):
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1)])
    market = _market()

    for name in V2_FEATURES:
        assert matrix_feature(market, name).sum() == 0


def test_v2_corrupt_table_returns_zeros(data_root: Path):
    path = _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1)])
    path.write_bytes(b"not a parquet file")
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    for name in V2_FEATURES:
        assert matrix_feature(market, name).sum() == 0


def test_v2_intraday_matrix_returns_zeros(data_root: Path):
    """分钟矩阵必须全 0 —— 按日期对齐会把收盘才可知信号泄漏到盘中。"""
    _write_v2_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    rows = []
    for day in DATES:
        for index, symbol in enumerate(SYMBOLS):
            price = 10.0 + index
            rows.append({
                "symbol": symbol, "name": symbol, "date": day,
                "open": price, "high": price, "low": price, "close": price,
                "volume": 1000.0,
            })
    market = build_market_data_matrix(pl.DataFrame(rows))
    # 伪造一个非零点的分钟时间轴
    object.__setattr__(market, "timestamps",
                       market.timestamps + np.int64(9 * 3600 * 1000 + 30 * 60 * 1000))

    for name in V2_FEATURES:
        assert matrix_feature(market, name).sum() == 0

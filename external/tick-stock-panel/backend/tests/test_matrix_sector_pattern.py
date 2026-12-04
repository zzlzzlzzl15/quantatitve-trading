"""板块形态信号 → 个股的惰性矩阵特征 (sector_pat_*)。

背景: 形态突破信号在板块层已验证有效, 但策略库跑在个股面板上, 因此引擎按板块
成分把信号映射到个股, 由 ``matrix_feature`` 惰性提供 (不新增矩阵构造点)。

覆盖:
- 正常对齐 (信号日 = 矩阵对应日, 原样等值对齐, 不做任何 shift);
- **无未来数据** (信号日之前的所有行必须为 0);
- fail-closed (文件缺失 / 列缺失 / 无成分股 / 日期对不上 / 分钟矩阵 → 全 0, 不抛异常);
- symbol 去交易所后缀匹配;
- 多板块归属语义 (任一板块命中 → 1; score 取命中板块中的最大值; frac 分母 = 全部所属板块);
- 模块级缓存按文件 mtime 失效。
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta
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
        "pattern": "double_bottom",
        "scale": "major",
    }


def _write_signal(root: Path, rows: list[dict]) -> Path:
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
# 时间轴口径
# ---------------------------------------------------------------------------


def test_matrix_timestamps_are_epoch_milliseconds_at_midnight():
    """特征实现依赖的时间轴编码: int64 毫秒, 日频矩阵恒为当日零点。"""
    market = _market()
    epoch = date(1970, 1, 1)
    assert market.timestamps.tolist() == [
        (day - epoch).days * 86_400_000 for day in DATES
    ]
    assert list(market.timestamp_labels) == [day.isoformat() for day in DATES]


# ---------------------------------------------------------------------------
# 正常对齐 + 无未来数据
# ---------------------------------------------------------------------------


def test_entry_signal_aligns_to_member_stock_on_signal_date(data_root: Path):
    _write_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, score=42.5)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    entry = matrix_feature(market, "sector_pat_entry")
    assert entry.dtype == np.uint8
    assert entry.shape == market.shape == (len(DATES), len(SYMBOLS))
    assert entry[2, COL_PINGAN] == 1
    # 非成分股恒 0; 信号日之外恒 0
    assert entry[:, COL_WANKE].sum() == 0
    assert entry[:, COL_PUDONG].sum() == 0
    assert entry[2, :].tolist() == [1, 0, 0]
    assert entry.sum() == 1


def test_no_future_data_before_signal_date(data_root: Path):
    """信号日 = T 时, T-1 及更早必须为 0 (最重要的一条)。"""
    _write_signal(data_root, [
        _sig(SECTOR_A, DATES[3], entry=1, exit=1, score=77.0),
    ])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    for name in ("sector_pat_entry", "sector_pat_exit", "sector_pat_score", "sector_pat_frac"):
        values = matrix_feature(market, name)
        assert values[:3, COL_PINGAN].sum() == 0, f"{name} 在信号日之前非零"
        assert values[:3, :].sum() == 0, f"{name} 在信号日之前非零"
    assert matrix_feature(market, "sector_pat_entry")[3, COL_PINGAN] == 1
    assert matrix_feature(market, "sector_pat_score")[3, COL_PINGAN] == pytest.approx(77.0)


def test_signal_after_matrix_range_never_leaks_backwards(data_root: Path):
    """矩阵窗口之后的信号不得出现在窗口内 (等值对齐, 无回填)。"""
    _write_signal(data_root, [_sig(SECTOR_A, DATES[3] + timedelta(days=30), entry=1, score=90.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_entry").sum() == 0
    assert matrix_feature(market, "sector_pat_score").sum() == 0
    assert matrix_feature(market, "sector_pat_frac").sum() == 0


def test_signal_dates_outside_matrix_are_ignored_without_shifting(data_root: Path):
    """信号表含窗口外日期时, 窗口内的对齐位置不发生偏移。"""
    _write_signal(data_root, [
        _sig(SECTOR_A, DATES[0] - timedelta(days=7), entry=1, score=11.0),
        _sig(SECTOR_A, DATES[1], entry=1, score=22.0),
        _sig(SECTOR_A, DATES[3] + timedelta(days=7), entry=1, score=33.0),
    ])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    entry = matrix_feature(market, "sector_pat_entry")
    score = matrix_feature(market, "sector_pat_score")
    assert entry[:, COL_PINGAN].tolist() == [0, 1, 0, 0]
    assert score[:, COL_PINGAN].tolist() == pytest.approx([0.0, 22.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# symbol 去后缀匹配
# ---------------------------------------------------------------------------


def test_symbol_suffix_is_stripped_for_constituent_match(data_root: Path):
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=50.0)])
    _write_members(data_root, [(SECTOR_A, "000001"), (SECTOR_A, "600000")])
    market = _market()

    entry = matrix_feature(market, "sector_pat_entry")
    assert entry[1, COL_PINGAN] == 1   # 000001.SZ → ticker 000001
    assert entry[1, COL_PUDONG] == 1   # 600000.SH → ticker 600000
    assert entry[1, COL_WANKE] == 0    # 000002 不在成分表


def test_symbol_without_exchange_suffix_still_matches(data_root: Path):
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=50.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market(symbols=["000001"])

    assert matrix_feature(market, "sector_pat_entry")[1, 0] == 1


# ---------------------------------------------------------------------------
# 多板块归属语义
# ---------------------------------------------------------------------------


def test_any_member_sector_hit_sets_entry(data_root: Path):
    """任一所属板块有买点 → entry=1 (放大的语义, 强度由 frac 表达)。"""
    _write_signal(data_root, [
        _sig(SECTOR_A, DATES[1], entry=0, score=95.0),   # 分数高但未命中
        _sig(SECTOR_B, DATES[1], entry=1, score=30.0),   # 命中但分数低
    ])
    _write_members(data_root, [(SECTOR_A, "000001"), (SECTOR_B, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_entry")[1, COL_PINGAN] == 1
    # score 只取**命中**板块的最大值, 不是全部板块的最大值
    assert matrix_feature(market, "sector_pat_score")[1, COL_PINGAN] == pytest.approx(30.0)
    assert matrix_feature(market, "sector_pat_frac")[1, COL_PINGAN] == pytest.approx(0.5)


def test_score_is_max_among_hit_sectors(data_root: Path):
    _write_signal(data_root, [
        _sig(SECTOR_A, DATES[1], entry=1, score=30.0),
        _sig(SECTOR_B, DATES[1], entry=1, score=80.0),
    ])
    _write_members(data_root, [(SECTOR_A, "000001"), (SECTOR_B, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_score")[1, COL_PINGAN] == pytest.approx(80.0)
    assert matrix_feature(market, "sector_pat_frac")[1, COL_PINGAN] == pytest.approx(1.0)


def test_score_is_zero_without_entry_hit(data_root: Path):
    """pat_score>0 但 pat_entry=0 的板块不贡献分数 (无买点命中 → 0)。"""
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=0, score=75.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_score").sum() == 0
    assert matrix_feature(market, "sector_pat_entry").sum() == 0
    assert matrix_feature(market, "sector_pat_frac").sum() == 0


def test_frac_denominator_counts_all_member_sectors(data_root: Path):
    """分母 = 该股全部所属板块数 (含信号表里没有的板块), 不是有信号行的板块数。"""
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    _write_members(data_root, [
        (SECTOR_A, "000001"),
        (SECTOR_B, "000001"),   # 成分表有, 信号表没有
        (SECTOR_C, "000001"),   # 成分表有, 信号表没有
    ])
    market = _market()

    frac = matrix_feature(market, "sector_pat_frac")
    assert frac.dtype == np.float32
    assert frac[1, COL_PINGAN] == pytest.approx(1 / 3)
    assert frac.sum() == pytest.approx(1 / 3)


def test_frac_is_zero_for_stock_without_constituents(data_root: Path):
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    frac = matrix_feature(market, "sector_pat_frac")
    assert frac[:, COL_WANKE].sum() == 0
    assert frac[:, COL_PUDONG].sum() == 0


def test_exit_is_any_member_sector_exit(data_root: Path):
    _write_signal(data_root, [
        _sig(SECTOR_A, DATES[1], entry=0, exit=1, score=20.0),
        _sig(SECTOR_B, DATES[1], entry=0, exit=0, score=20.0),
    ])
    _write_members(data_root, [(SECTOR_A, "000001"), (SECTOR_B, "000001")])
    market = _market()

    exit_ = matrix_feature(market, "sector_pat_exit")
    assert exit_.dtype == np.uint8
    assert exit_[1, COL_PINGAN] == 1
    assert exit_.sum() == 1
    # 回避信号不产生买点
    assert matrix_feature(market, "sector_pat_entry").sum() == 0


def test_same_day_entry_and_exit_both_reported(data_root: Path):
    """数据里存在 entry 与 exit 同时为 1 的行 (2023-10-31 884293.TI), 两者都要如实暴露。"""
    _write_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, exit=1, score=61.8)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_entry")[2, COL_PINGAN] == 1
    assert matrix_feature(market, "sector_pat_exit")[2, COL_PINGAN] == 1
    assert matrix_feature(market, "sector_pat_score")[2, COL_PINGAN] == pytest.approx(61.8)


# ---------------------------------------------------------------------------
# fail-closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["sector_pat_entry", "sector_pat_exit", "sector_pat_score", "sector_pat_frac"]
)
def test_missing_data_files_return_zeros(data_root: Path, name: str):
    market = _market()
    values = matrix_feature(market, name)
    assert values.shape == market.shape
    assert values.dtype == (np.uint8 if name.endswith(("entry", "exit")) else np.float32)
    assert values.sum() == 0


def test_missing_signal_file_returns_zeros(data_root: Path):
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()
    assert matrix_feature(market, "sector_pat_entry").sum() == 0


def test_missing_constituents_file_returns_zeros(data_root: Path):
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    market = _market()
    assert matrix_feature(market, "sector_pat_entry").sum() == 0
    assert matrix_feature(market, "sector_pat_frac").sum() == 0


def test_missing_signal_column_returns_zeros(data_root: Path):
    """列缺失 → 全 0 (缺数据即形态不成立, 与 indicators/patterns.py 同一约定)。"""
    path = data_root / "sector_pattern_signal"
    path.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "sector": [SECTOR_A],
        "date": [DATES[1]],
        "pat_entry": pl.Series([1], dtype=pl.Int8),
        "pat_exit": pl.Series([0], dtype=pl.Int8),
    }).write_parquet(path / "part.parquet")
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    for name in ("sector_pat_entry", "sector_pat_exit", "sector_pat_score", "sector_pat_frac"):
        assert matrix_feature(market, name).sum() == 0


def test_missing_constituent_column_returns_zeros(data_root: Path):
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    path = data_root / "sector_constituents"
    path.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"sector": [SECTOR_A]}).write_parquet(path / "part.parquet")
    market = _market()

    assert matrix_feature(market, "sector_pat_entry").sum() == 0


def test_corrupt_parquet_returns_zeros(data_root: Path):
    path = data_root / "sector_pattern_signal"
    path.mkdir(parents=True, exist_ok=True)
    (path / "part.parquet").write_bytes(b"not a parquet file")
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_entry").sum() == 0


def test_sector_without_constituents_returns_zeros(data_root: Path):
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    _write_members(data_root, [(SECTOR_B, "000001")])   # 信号板块与成分板块无交集
    market = _market()

    assert matrix_feature(market, "sector_pat_entry").sum() == 0


def test_intraday_matrix_returns_zeros(data_root: Path):
    """分钟矩阵按日期对齐会把收盘才可知的信号泄漏到盘中 bar ⇒ fail-closed 全 0。"""
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])

    def _rows(column: str, stamps: list) -> list[dict]:
        return [
            {
                "symbol": "000001.SZ",
                "name": "000001.SZ",
                column: stamp,
                "open": 10.0,
                "high": 10.0,
                "low": 10.0,
                "close": 10.0,
                "volume": 1000.0,
            }
            for stamp in stamps
        ]

    # 同一批日期的日频矩阵必须命中 —— 证明信号数据本身可读, 全 0 来自分钟矩阵的拒绝。
    daily = build_market_data_matrix(pl.DataFrame(_rows("date", DATES[:2])))
    assert matrix_feature(daily, "sector_pat_entry")[:, 0].tolist() == [0, 1]

    intraday = build_market_data_matrix(
        pl.DataFrame(_rows("datetime", [
            datetime(2024, 1, 2, 9, 30),
            datetime(2024, 1, 2, 15, 0),
            datetime(2024, 1, 3, 9, 30),   # 信号日盘中 —— 收盘才可知, 不得可见
            datetime(2024, 1, 3, 15, 0),
        ])).with_columns(pl.col("datetime").cast(pl.Datetime("ms")))
    )
    assert intraday.shape == (4, 1)
    for name in ("sector_pat_entry", "sector_pat_exit", "sector_pat_score", "sector_pat_frac"):
        assert matrix_feature(intraday, name).sum() == 0


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------


def test_cache_is_invalidated_by_file_mtime(data_root: Path):
    signal_path = _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    first = matrix_feature(market, "sector_pat_entry")
    assert first[:, COL_PINGAN].tolist() == [0, 1, 0, 0]

    _write_signal(data_root, [_sig(SECTOR_A, DATES[2], entry=1, score=40.0)])
    stat = signal_path.stat()
    os.utime(signal_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))

    second = matrix_feature(market, "sector_pat_entry")
    assert second[:, COL_PINGAN].tolist() == [0, 0, 1, 0]


def test_repeated_calls_do_not_reread_files(data_root: Path, monkeypatch: pytest.MonkeyPatch):
    """第二次调用必须命中模块级缓存 (不重读盘)。"""
    _write_signal(data_root, [_sig(SECTOR_A, DATES[1], entry=1, score=40.0)])
    _write_members(data_root, [(SECTOR_A, "000001")])
    market = _market()

    assert matrix_feature(market, "sector_pat_entry")[1, COL_PINGAN] == 1

    import app.backtest.matrix as matrix_module

    def _boom(*args, **kwargs):
        raise AssertionError("模块级缓存失效: 不应重新解析 parquet")

    monkeypatch.setattr(matrix_module, "_build_sector_pattern_tables", _boom)
    assert matrix_feature(market, "sector_pat_entry")[1, COL_PINGAN] == 1
    assert matrix_feature(market, "sector_pat_score")[1, COL_PINGAN] == pytest.approx(40.0)
    assert matrix_feature(market, "sector_pat_frac")[1, COL_PINGAN] == pytest.approx(1.0)

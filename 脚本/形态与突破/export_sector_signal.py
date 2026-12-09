"""把板块层形态突破信号导出为策略库可消费的日频信号表。

## 为什么需要

策略库 (`data/strategies/custom/*.py`) 跑在**个股**面板上 (`MarketDataMatrix`
是 time × symbol 的股票 OHLCV)。但本项目**已验证的形态 alpha 在板块层**
(见 `docs/SHAPE_SCORE_POSITION_SIZING.md` / `docs/REGIME_CONDITIONAL_ANALYSIS.md`):

- 板块层: 底部形态在 S3 准备反弹状态下 5/5 年为正, walk-forward pooled t=+4.73
- 个股层: 底部形态**全部显著跑输** (最差 t=-9.56), 只有双顶 major/grand 是有效回避

所以要让形态信号进策略库, 必须走「**板块出信号 → 买该板块的个股**」这条路。
本脚本产出引擎侧需要的那张日频信号表。

## 产物

`external/tick-stock-panel/data/sector_pattern_signal/part.parquet`

| 列 | 类型 | 含义 |
|---|---|---|
| `sector` | str | 板块代码, 如 `881101.TI` |
| `date` | Date | 信号日 = 形态**突破日** (收盘确认) |
| `pat_entry` | Int8 | 1 = 当日有**已验证**底部形态突破颈线 (可买点) |
| `pat_exit` | Int8 | 1 = 当日有**已验证**顶部形态跌破颈线 (应回避) |
| `pat_entry_raw` | Int8 | 1 = 当日有**任意**底部形态突破 (未过白名单) |
| `pat_exit_raw` | Int8 | 1 = 当日有**任意**顶部形态跌破 |
| `pat_score` | Float32 | 形态分数 0~100 (四特征当日横截面分位均值) |
| `pattern` | str | 形态英文名 (审计用) |
| `scale` | str | minor / major / grand (审计用) |

## 点时正确性

**信号日 = `breakout_date`**, 即形态突破颈线的那根 K 线**收盘时**才可知
(颈线由已确认的枢轴点算出, 枢轴确认滞后 `confirmed_at = pivot_at + right`)。
因此策略在 T 日收盘看到信号, **最早 T+1 开盘成交** —— 与本项目全部回测口径一致。

⚠️ 不要把信号日提前到 `formed_date` (形态几何形成日) —— 那是未来信息。

## 板块成分

`data/sector_index/constituents.parquet` (81,072 条关系 / 5,585 只个股),
`tick` 列**没有交易所后缀** (`000001`), 而策略库的 symbol 带后缀 (`000001.SZ`)。
引擎侧对齐时需要去后缀匹配。

用法:
  .venv/bin/python 脚本/形态与突破/export_sector_signal.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

from quantlab.patterns.signal_scorecard import AVOID_SIGNALS, VALID_BUY_SIGNALS  # noqa: E402
from quantlab.patterns.shape_score import add_shape_scores  # noqa: E402

TSP_DATA = ROOT / "external" / "tick-stock-panel" / "data"
OUT_DIR = TSP_DATA / "sector_pattern_signal"
EVENTS = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
CONSTITUENTS = ROOT / "data" / "sector_index" / "constituents.parquet"


def main() -> None:
    if not EVENTS.exists():
        raise SystemExit(f"板块突破事件不存在: {EVENTS}\n请先运行 backtest_breakouts")

    ev = pl.read_parquet(EVENTS)
    ev = ev.with_columns(pl.col("breakout_date").cast(pl.Date))

    # ⚠️ 形态分数的横截面分位必须在**全部**事件上算, 不能只在白名单子集上算 ——
    #    否则排名相对于一个被筛过的子集, 分数含义会随白名单漂移。
    ev = add_shape_scores(ev)

    buy_keys = {f"{p}|{s}" for p, s in VALID_BUY_SIGNALS}
    avoid_keys = {f"{p}|{s}" for p, s in AVOID_SIGNALS}
    ev = ev.with_columns(
        (pl.col("pattern") + "|" + pl.col("scale")).alias("pkey"))

    ev = ev.with_columns([
        (pl.col("direction").eq("bottom") & pl.col("pkey").is_in(buy_keys))
        .cast(pl.Int8).alias("pat_entry"),
        (pl.col("direction").eq("top") & pl.col("pkey").is_in(avoid_keys))
        .cast(pl.Int8).alias("pat_exit"),
        pl.col("direction").eq("bottom").cast(pl.Int8).alias("pat_entry_raw"),
        pl.col("direction").eq("top").cast(pl.Int8).alias("pat_exit_raw"),
    ])

    # 同一 (板块, 日期) 可能命中多个形态 → 聚合: 任一命中即置 1。
    # ⚠️ 审计列 (pattern/scale) 必须取**真正触发信号**的那个形态, 不能只按分数取最高 ——
    #    否则会出现「pat_entry=1 但 pattern 显示 cup_handle」这种自相矛盾的行
    #    (cup_handle 不在已验证买点白名单里), 读表的人会以为杯状带柄是买点。
    ev = ev.with_columns(
        (pl.col("pat_entry") + pl.col("pat_exit")).alias("_trig"))
    sig = ev.group_by(["symbol", "breakout_date"]).agg([
        pl.col("pat_entry").max(),
        pl.col("pat_exit").max(),
        pl.col("pat_entry_raw").max(),
        pl.col("pat_exit_raw").max(),
        pl.col("shape_score").max().alias("pat_score"),
        # 优先取触发了信号的形态; 都没触发时 (只有 raw) 再按分数取
        pl.col("pattern").sort_by(
            [pl.col("_trig"), pl.col("shape_score")], descending=[True, True]
        ).first(),
        pl.col("scale").sort_by(
            [pl.col("_trig"), pl.col("shape_score")], descending=[True, True]
        ).first(),
    ]).rename({"symbol": "sector", "breakout_date": "date"})

    sig = sig.with_columns([
        pl.col("pat_score").cast(pl.Float32),
        pl.col("pat_entry").cast(pl.Int8),
        pl.col("pat_exit").cast(pl.Int8),
        pl.col("pat_entry_raw").cast(pl.Int8),
        pl.col("pat_exit_raw").cast(pl.Int8),
    ]).select(["sector", "date", "pat_entry", "pat_exit",
               "pat_entry_raw", "pat_exit_raw", "pat_score",
               "pattern", "scale"]).sort(["sector", "date"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sig.write_parquet(OUT_DIR / "part.parquet")

    # 板块成分也一并放进 TSP 数据目录, 引擎侧要用
    if CONSTITUENTS.exists():
        cons = pl.read_parquet(CONSTITUENTS).select(["sector", "ticker"])
        cons_dir = TSP_DATA / "sector_constituents"
        cons_dir.mkdir(parents=True, exist_ok=True)
        cons.write_parquet(cons_dir / "part.parquet")
        print(f"板块成分: {cons.height} 条关系 → {cons_dir}")
    else:
        print(f"⚠️ 板块成分缺失: {CONSTITUENTS}")

    n_entry = int(sig["pat_entry"].sum())
    n_exit = int(sig["pat_exit"].sum())
    print(f"\n信号表: {sig.height} 行 / {sig['sector'].n_unique()} 个板块 → {OUT_DIR}")
    print(f"  已验证买点 {n_entry} 条, 已验证回避 {n_exit} 条")
    print(f"  未过白名单的底部突破 {int(sig['pat_entry_raw'].sum())} 条, "
          f"顶部跌破 {int(sig['pat_exit_raw'].sum())} 条")
    print(f"  日期范围 {sig['date'].min()} ~ {sig['date'].max()}")
    print(f"  分数范围 {sig['pat_score'].min():.1f} ~ {sig['pat_score'].max():.1f}")
    print("\n样例:")
    with pl.Config(tbl_width_chars=160):
        print(sig.filter(pl.col("pat_entry") == 1).tail(6))


if __name__ == "__main__":
    main()

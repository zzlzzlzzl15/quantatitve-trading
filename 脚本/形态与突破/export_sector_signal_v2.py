"""导出 v2 板块形态信号表 (给引擎的 `sector_pat_v2_*` 惰性特征用)。

## 与 v1 (`export_sector_signal.py`) 的差别

| | v1 | v2 |
|---|---|---|
| 事件来源 | `sector_breakouts.parquet` (default 档, 头肩底检测有 bug) | `v2/sector_breakouts.parquet` (wide 档 + 修正后的检测器) |
| 白名单 | **全样本**挖出来的 → 含选择偏误 | **walk-forward**: 每一年的白名单只用该年之前的数据挖 |
| 输出目录 | `data/sector_pattern_signal/` | `data/sector_pattern_signal_v2/` |
| 引擎特征 | `sector_pat_entry/exit/score/frac` | `sector_pat_v2_entry/exit/score/frac` |

**walk-forward 白名单直接烘进信号表**是 v2 最重要的口径改进:
v1 的信号表用的是全样本白名单 (2024-2026 占了样本的 74%),
所以 v1 端到端回测的 +21.19% 是选择偏误的产物 (walk-forward 后变成 -9.27%)。
v2 的表里, 2024 年的买点只由 2023 年及之前的数据决定, 2025 年的只由 2024 年及之前决定 ——
**信号表本身就是样本外的**。

## 产物

`external/tick-stock-panel/data/sector_pattern_signal_v2/part.parquet`

| 列 | 类型 | 含义 |
|---|---|---|
| `sector` | str | 板块代码 |
| `date` | Date | 信号日 = 形态**突破日** (收盘确认) |
| `pat_entry` | Int8 | 1 = 当日有**当年白名单内**的底部形态突破 (买点) |
| `pat_exit` | Int8 | 1 = 当日有**当年回避集合内**的顶部形态跌破 |
| `pat_entry_raw` | Int8 | 1 = 当日有**任意**底部形态突破 (未过白名单) |
| `pat_exit_raw` | Int8 | 1 = 当日有**任意**顶部形态跌破 |
| `pat_score` | Float32 | 形态分数 0~100 (四特征当日横截面分位均值) |
| `pattern` / `scale` | str | 实际触发信号的形态与级别 (审计用) |
| `ret_score` | Float32 | 检索条件均值 (点时) —— **仅供人工复核**, 已证方向上不可用 |

## 点时正确性

**信号日 = `breakout_date`** (突破日收盘才可知), 引擎不做任何 shift,
T+1 开盘成交由引擎统一处理 —— 与本项目全部回测口径一致。

用法:
    .venv/bin/python 脚本/形态与突破/export_sector_signal_v2.py
    .venv/bin/python 脚本/形态与突破/export_sector_signal_v2.py --use-full-sample-whitelist
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

TSP_DATA = ROOT / "external" / "tick-stock-panel" / "data"
V2_DIR = ROOT / "reports" / "pattern_events" / "v2"
EVENTS = V2_DIR / "sector_breakouts.parquet"
WHITELISTS = V2_DIR / "yearly_whitelists.json"
OUT_DIR = TSP_DATA / "sector_pattern_signal_v2"


def _whitelist_lookup(wl: dict[str, dict]) -> dict[str, tuple[set[str], set[str]]]:
    """{年份: (买入集合, 回避集合)}。"""
    out: dict[str, tuple[set[str], set[str]]] = {}
    for year, w in wl.items():
        out[str(year)] = (set(w.get("buy", [])), set(w.get("avoid", [])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(EVENTS))
    ap.add_argument("--whitelists", default=str(WHITELISTS))
    ap.add_argument("--use-full-sample-whitelist", action="store_true",
                    help="用全样本白名单 (乐观上界, 仅供对照; 默认用 walk-forward)")
    ap.add_argument("--min-year", type=int, default=0,
                    help="信号日早于该年的一律不发 (walk-forward 第一年没有先验)")
    args = ap.parse_args()

    events_path = Path(args.events)
    if not events_path.exists():
        raise SystemExit(f"v2 事件不存在: {events_path}\n请先运行 backtest_breakouts --profile wide")

    wl_path = Path(args.whitelists)
    if not wl_path.exists():
        raise SystemExit(f"v2 白名单不存在: {wl_path}\n请先运行 validate_v2_patterns.py")
    yearly = _whitelist_lookup(json.loads(wl_path.read_text(encoding="utf-8")))

    ev = pl.read_parquet(events_path).with_columns(pl.col("breakout_date").cast(pl.Date))
    # 形态分数的横截面分位必须在**全部**事件上算, 不能只在白名单子集上算 ——
    # 否则排名相对于一个被筛过的子集, 分数含义会随白名单漂移。
    from quantlab.patterns.shape_score import add_shape_scores
    ev = add_shape_scores(ev)

    ev = ev.with_columns(
        pl.concat_str([pl.col("pattern"), pl.lit("|"), pl.col("scale")]).alias("pkey"))
    ev = ev.with_columns(pl.col("breakout_date").dt.year().cast(pl.Utf8).alias("ev_year"))

    def _kind(row) -> str:
        year = row["ev_year"]
        if args.use_full_sample_whitelist:
            # 全样本口径: 用最新一年的白名单近似 (含未来, 仅供对照)
            buy, avoid = yearly.get(max(yearly), (set(), set()))
        else:
            buy, avoid = yearly.get(year, (set(), set()))
        if row["pkey"] in buy and row["direction"] == "bottom":
            return "buy"
        if row["pkey"] in avoid and row["direction"] == "top":
            return "avoid"
        return "none"

    ev = ev.with_columns(
        pl.struct(["pkey", "ev_year", "direction"]).map_elements(
            _kind, return_dtype=pl.Utf8).alias("signal_kind"))
    ev = ev.with_columns([
        (pl.col("signal_kind") == "buy").cast(pl.Int8).alias("pat_entry"),
        (pl.col("signal_kind") == "avoid").cast(pl.Int8).alias("pat_exit"),
        pl.col("direction").eq("bottom").cast(pl.Int8).alias("pat_entry_raw"),
        pl.col("direction").eq("top").cast(pl.Int8).alias("pat_exit_raw"),
    ])

    # 检索条件均值 (点时) —— 仅作人工复核用, 方向上已证不可用 (见 POC 报告)
    ret_col = pl.lit(None, dtype=pl.Float32).alias("ret_score")
    ret_path = V2_DIR / "retrieval_scores.parquet"
    if ret_path.exists():
        ret = pl.read_parquet(ret_path).select(
            ["symbol", "breakout_date", "ret_score", "ret_n"])
        ret = ret.with_columns(pl.col("breakout_date").cast(pl.Date))
        ev = ev.join(ret, on=["symbol", "breakout_date"], how="left")
        ret_col = pl.col("ret_score").cast(pl.Float32)
    else:
        print(f"⚠️ 未找到检索分数 {ret_path} —— ret_score 列将为空 "
              f"(先跑 compute_retrieval_scores.py)")

    # 同一 (板块, 日期) 可能命中多个形态 → 聚合: 任一命中即置 1。
    # 审计列 (pattern/scale) 必须取**真正触发信号**的那个形态。
    ev = ev.with_columns((pl.col("pat_entry") + pl.col("pat_exit")).alias("_trig"))
    sig = ev.group_by(["symbol", "breakout_date"]).agg([
        pl.col("pat_entry").max(),
        pl.col("pat_exit").max(),
        pl.col("pat_entry_raw").max(),
        pl.col("pat_exit_raw").max(),
        pl.col("shape_score").max().alias("pat_score"),
        pl.col("pattern").sort_by(
            [pl.col("_trig"), pl.col("shape_score")], descending=[True, True]
        ).first(),
        pl.col("scale").sort_by(
            [pl.col("_trig"), pl.col("shape_score")], descending=[True, True]
        ).first(),
        ret_col.max(),
    ]).rename({"symbol": "sector", "breakout_date": "date"})

    sig = sig.with_columns([
        pl.col("pat_score").cast(pl.Float32),
        pl.col("pat_entry").cast(pl.Int8),
        pl.col("pat_exit").cast(pl.Int8),
        pl.col("pat_entry_raw").cast(pl.Int8),
        pl.col("pat_exit_raw").cast(pl.Int8),
    ]).select(["sector", "date", "pat_entry", "pat_exit",
               "pat_entry_raw", "pat_exit_raw", "pat_score",
               "pattern", "scale", "ret_score"]).sort(["sector", "date"])

    if args.min_year:
        sig = sig.filter(pl.col("date").dt.year() >= args.min_year)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sig.write_parquet(OUT_DIR / "part.parquet")

    n_entry = int(sig["pat_entry"].sum())
    n_exit = int(sig["pat_exit"].sum())
    print(f"信号表: {sig.height} 行 / {sig['sector'].n_unique()} 个板块 → {OUT_DIR}")
    print(f"  白名单买点 {n_entry} 条, 白名单回避 {n_exit} 条")
    print(f"  未过白名单的底部突破 {int(sig['pat_entry_raw'].sum())} 条, "
          f"顶部跌破 {int(sig['pat_exit_raw'].sum())} 条")
    print(f"  日期范围 {sig['date'].min()} ~ {sig['date'].max()}")
    print(f"  分数范围 {sig['pat_score'].min():.1f} ~ {sig['pat_score'].max():.1f}")
    print("\n样例 (买点):")
    with pl.Config(tbl_width_chars=160):
        print(sig.filter(pl.col("pat_entry") == 1).tail(6))


if __name__ == "__main__":
    main()

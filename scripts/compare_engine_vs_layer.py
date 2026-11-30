#!/usr/bin/env python3
"""引擎真实回测 vs 因子分层口径 —— 逐日配对, 定位差异来源。

要回答的问题
------------
同一份数据、同一套选股逻辑 (池内 20 日均成交额最小的 5 只), 两条路径给出的
收益差很多:
  * 分层口径 (scripts/evaluate_factors_v3.py): 全样本年化 +17.1%
  * 引擎口径 (open_t+1 撮合 + 真实成本):  年化 -5.3%
本脚本按「信号日」把两边逐日配对, 分别拆出:
  1. **选股重合度** —— 引擎当天买入的票 vs 分层当天选的 top5, 重合多少
     (重合度低 ⇒ 选股逻辑或排名口径仍不一致)
  2. **逐笔收益差** —— 对同一只票、同一段持有期, 分层算的和引擎算的差多少
     (差额 ≈ 成本 ⇒ 引擎正确; 差额大 ⇒ 引擎有别的问题)
  3. **池内分位** —— 引擎买入票的 amt20 在当日池内的分位 (验证打分方向)

用法:
    python scripts/compare_engine_vs_layer.py
    python scripts/compare_engine_vs_layer.py --tag scan_dormant --scenario rev_liq
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_factors_v3 import (  # noqa: E402
    add_day_index,
    add_factors,
    add_forwards,
    add_pool_flag,
    add_pool_rank,
    load_panel,
)

OUT_DIR = ROOT / "reports" / "backtest_small_cap"


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="scan_dormant")
    parser.add_argument("--scenario", default="rev_liq")
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--rebalance", type=int, default=10)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--max-price", type=float, default=50.0)
    parser.add_argument("--min-amount-yi", type=float, default=0.5)
    parser.add_argument("--max-annual-vol", type=float, default=1.0)
    args = parser.parse_args()

    path = OUT_DIR / f"{args.tag}_{args.scenario}.json"
    if not path.exists():
        log(f"缺引擎结果: {path}")
        return 1
    eng = json.loads(path.read_text(encoding="utf-8"))
    trades = eng.get("trades", [])

    df = load_panel(args.start, args.end)
    df = add_factors(df)
    df = add_forwards(df, args.horizon)
    df = add_pool_flag(df, args.max_price, args.min_amount_yi, args.max_annual_vol)
    df = add_day_index(df)
    # rank=1 → 池内 20 日均成交额 **最小** (与引擎 reverse_liquidity 同向)
    df = add_pool_rank(df, "amt20", descending=False)
    df = df.with_columns(pl.col("_rk_amt20_a").alias("pick"))

    # 池内 amt20 分位 (用于验证引擎买入票的方向)
    pool_stats = (
        df.filter(pl.col("in_pool"))
        .group_by("date")
        .agg(pl.col("amt20").median().alias("pool_med"),
             pl.col("amt20").max().alias("pool_max"),
             pl.col("amt20").min().alias("pool_min"))
    )

    layer = (
        df.filter(pl.col("pick").is_not_null()
                  & (pl.col("pick") <= args.top_n)
                  & (pl.col("day_idx") % args.rebalance == 0)
                  & pl.col("fwd_open").is_not_null())
        .select("date", "symbol", "pick", "amt20", "fwd_open", "fwd_close")
    )
    layer_by_day: dict[str, list[dict]] = defaultdict(list)
    for row in layer.iter_rows(named=True):
        layer_by_day[str(row["date"])].append(row)

    # 引擎按信号日分组
    eng_by_day: dict[str, list[dict]] = defaultdict(list)
    for t in trades:
        key = t.get("entry_signal_date") or t.get("entry_date")
        eng_by_day[str(key)].append(t)

    common_days = sorted(set(layer_by_day) & set(eng_by_day))
    log("")
    log("═" * 100)
    log(f"引擎场景 {args.scenario}  交易 {len(trades)} 笔  涉及信号日 {len(eng_by_day)} 天")
    log(f"分层口径调仓日 {len(layer_by_day)} 天  两边都有数据的 {len(common_days)} 天")
    log("═" * 100)

    if not common_days:
        log("没有共同信号日")
        return 1

    # ── 1. 选股重合度 ────────────────────────────────────────────
    overlaps: list[float] = []
    for day in common_days:
        lset = {r["symbol"] for r in layer_by_day[day]}
        eset = {t["symbol"] for t in eng_by_day[day]}
        if lset:
            overlaps.append(len(lset & eset) / len(lset))
    avg_ov = sum(overlaps) / len(overlaps)
    log(f"  选股平均重合度: {avg_ov:.1%}  (100% = 引擎与分层选完全一样的票)")

    # ── 2. 逐笔收益差 (引擎 pnl 已扣成本, 分层 fwd_open 未扣) ─────
    layer_map: dict[tuple[str, str], dict] = {}
    for day in common_days:
        for r in layer_by_day[day]:
            layer_map[(day, r["symbol"])] = r
    diffs: list[float] = []
    pairs = 0
    for day in common_days:
        for t in eng_by_day[day]:
            key = (day, t["symbol"])
            if key in layer_map:
                pairs += 1
                diffs.append(t.get("pnl_pct", 0.0) - layer_map[key]["fwd_open"])
    if diffs:
        diffs_sorted = sorted(diffs)
        log(f"  可比对 {pairs} 笔   引擎 pnl − 分层 fwd_open: "
            f"均值 {sum(diffs) / len(diffs):+.3%}  "
            f"中位 {diffs_sorted[len(diffs_sorted) // 2]:+.3%}  "
            f"最小 {diffs_sorted[0]:+.2%}  最大 {diffs_sorted[-1]:+.2%}")
        log("    (差额应 ≈ 往返成本 0.35%; 显著偏离说明引擎口径有问题)")
    else:
        log("  没有可逐笔比对的样本")

    # ── 3. 引擎买入票的 amt20 池内分位 ───────────────────────────
    pool_lookup = {str(r["date"]): r for r in pool_stats.iter_rows(named=True)}
    layer_dates = set(layer_by_day)
    pcts: list[float] = []
    sample: list[tuple[str, float, float, str]] = []
    for day in common_days:
        stats = pool_lookup.get(day)
        if not stats:
            continue
        lo = stats["pool_min"]
        hi = stats["pool_max"]
        if hi <= lo:
            continue
        for t in eng_by_day[day]:
            r = layer_map.get((day, t["symbol"]))
            if not r:
                continue
            pct = (r["amt20"] - lo) / (hi - lo)
            pcts.append(pct)
            if len(sample) < 10:
                sample.append((day, r["amt20"], pct, t["symbol"]))
    if pcts:
        pcts_sorted = sorted(pcts)
        log(f"  引擎买入票的池内 amt20 分位: 均值 {sum(pcts) / len(pcts):.1%}  "
            f"中位 {pcts_sorted[len(pcts_sorted) // 2]:.1%}  "
            f"(应远低于 50% ⇒ 打分方向确实是「成交额小优先」)")
        log("    样本:")
        for day, amt, pct, sym in sample:
            log(f"      {day}  {sym}  amt20 {amt:.3f} 亿  分位 {pct:.1%}")

    # ── 4. 两边各自在共同日期上的收益对比 ────────────────────────
    def layer_mean(days: list[str]) -> float:
        vals = []
        for day in days:
            rows = layer_by_day.get(day, [])
            if rows:
                vals.append(sum(r["fwd_open"] for r in rows) / len(rows))
        return sum(vals) / len(vals) if vals else float("nan")

    def eng_mean(days: list[str]) -> float:
        vals = []
        for day in days:
            rows = eng_by_day.get(day, [])
            if rows:
                vals.append(sum(t.get("pnl_pct", 0.0) for t in rows) / len(rows))
        return sum(vals) / len(vals) if vals else float("nan")

    lm, em = layer_mean(common_days), eng_mean(common_days)
    log(f"  共同信号日上: 分层 mean fwd_open {lm:+.3%}  引擎 mean pnl {em:+.3%}  "
        f"差 {em - lm:+.3%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

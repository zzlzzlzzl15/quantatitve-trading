#!/usr/bin/env python3
"""引擎回测结果分解诊断 —— 定位「分层口径 +17% vs 引擎 -5%」的损耗来源。

分解四个可能的损耗源
--------------------
1. **止损损耗**: 引擎有 STOP_LOSS=-12%, 分层口径没有。微盘冷门股连续跌停时
   止损单按止损价成交 → 被击穿; 且被止损的票往往随后反弹 → 砍掉了右尾。
2. **离场结构**: exit_reason 分布 (signal / max_hold / stop_loss / end)。
3. **选股方向是否真的生效**: 引擎买入股票在池内的 amt20 分位
   (rev_liq 应显著低于 100%, liq 应显著高于 50%)。
4. **成交价偏差**: entry_signal_date 的收盘价 → entry_date 的开盘价
   (隔夜跳空), 看是否系统性买贵。

用法:
    python 脚本/工具/diagnose_dormant.py
    python 脚本/工具/diagnose_dormant.py --tag scan_dormant
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
OUT_DIR = ROOT / "reports" / "backtest_small_cap"


def log(msg: str) -> None:
    print(msg, flush=True)


def reason_breakdown(trades: list[dict], label: str) -> None:
    agg: dict[str, list] = defaultdict(list)
    for t in trades:
        agg[t.get("exit_reason", "?")].append(t)
    log(f"  ── {label} ──")
    log(f"     {'离场原因':<12}{'笔数':>7}{'占比':>8}{'均持仓天':>10}"
        f"{'均pnl%':>10}{'总盈亏(元)':>14}{'最差pnl%':>10}")
    total = len(trades)
    for reason, ts in sorted(agg.items(), key=lambda kv: -len(kv[1])):
        n = len(ts)
        mean_pnl = sum(t.get("pnl_pct", 0.0) for t in ts) / n
        total_pnl = sum(t.get("pnl_amount", 0.0) for t in ts)
        worst = min(t.get("pnl_pct", 0.0) for t in ts)
        mean_dur = sum(t.get("duration", 0) for t in ts) / n
        log(f"     {reason:<12}{n:>7}{n / total:>8.1%}{mean_dur:>10.1f}"
            f"{mean_pnl:>10.2%}{total_pnl:>14,.0f}{worst:>10.2%}")
    worst_trades = sorted(trades, key=lambda t: t.get("pnl_pct", 0.0))[:8]
    log("     最差 8 笔:")
    for t in worst_trades:
        log(f"       {t.get('symbol'):<12}{t.get('entry_date')} → {t.get('exit_date')} "
            f"pnl {t.get('pnl_pct', 0):>8.2%}  {t.get('exit_reason', '?'):<10}"
            f"score {t.get('entry_score')}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="scan_dormant")
    args = parser.parse_args()

    for name in ("rev_liq", "liq", "low_vol", "random"):
        path = OUT_DIR / f"{args.tag}_{name}.json"
        if not path.exists():
            log(f"跳过 {name} (缺 {path.name})")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        trades = data.get("trades", [])
        stats = data.get("stats", {})
        log("")
        log("═" * 100)
        log(f"场景 {name}   交易 {len(trades)} 笔   "
            f"引擎汇总年化 {stats.get('annual_return', float('nan')):+.2%} "
            f"回撤 {stats.get('max_drawdown', float('nan')):.1%}")
        log("═" * 100)
        reason_breakdown(trades, "离场原因分解")

        scores = [t.get("entry_score", 0.0) for t in trades]
        if scores:
            scores_sorted = sorted(scores)
            log(f"     entry_score: 均值 {sum(scores) / len(scores):.2f}  "
                f"中位 {scores_sorted[len(scores_sorted) // 2]:.2f}  "
                f"最大 {scores_sorted[-1]:.2f}")

        # 隔夜跳空: entry_signal_date 收盘 → entry_date 开盘 的价格变化
        # 用 entry_price (次日开盘×滑点) 与 exit_price 无法直接反推, 这里只统计
        # 「买入日即最大亏损日」的比例作为粗略代理。
        same_day = [t for t in trades if t.get("duration", 0) <= 1]
        log(f"     持有 ≤1 天即平仓: {len(same_day)} 笔 "
            f"({len(same_day) / max(len(trades), 1):.1%})  "
            f"其中均pnl {sum(t.get('pnl_pct', 0) for t in same_day) / max(len(same_day), 1):+.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

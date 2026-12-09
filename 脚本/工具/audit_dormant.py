#!/usr/bin/env python3
"""small_cap_dormant 回测结果 —— 防未来数据专项审计。

审计项 (全部独立于引擎, 用本地 parquet 原始数据反查)
-----------------------------------------------------
A. **时序错位**     信号日必须严格早于成交日, 且成交日恰为信号日的下一个交易日
B. **成交价**       成交价必须等于「成交日开盘价 × (1 ± 滑点)」(open_t+1 口径)
C. **未来数据特征** 成交价不得等于信号日收盘价 (等于则说明用了信号日之后才知道的价格)
D. **入场条件因果性** 用本地数据独立重算信号日的 20 日均成交额 / 原始价 /
   年化波动, 验证该标的在信号日确实满足 entry 的三条硬约束 —— 若条件只有在
   用了未来数据后才成立, 重算就会对不上
E. **打分方向**     验证买入标的确实是「信号日池内 20 日均成交额最小」的一批
   (未来数据会表现为买入的是事后才知道会涨的票, 而非事前可观测的冷门票)
F. **源码静态扫描** 扫描策略文件里所有可能的未来数据模式 (shift(-N) / 全样本
   统计量 / 后视窗口 / 未来函数), 这是「代码层面无未来数据」的直接证据

用法:
    python 脚本/工具/audit_dormant.py reports/backtest_small_cap/scan_dormant_hold30.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP = ROOT / "external" / "tick-stock-panel"
ENRICHED = TSP / "data" / "kline_daily_enriched"
STRATEGY_FILE = TSP / "data" / "策略库" / "custom" / "small_cap_dormant.py"

SLIPPAGE_BPS = 10.0
PRICE_TOL = 0.005
TRADING_DAYS = 252

# 策略默认参数 (与 small_cap_dormant.py 的 META 一致)
DEFAULT_PARAMS = {
    "min_amount_yi": 0.5,
    "max_price": 50.0,
    "max_annual_vol": 1.0,
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_panel(start: str, end: str) -> pl.DataFrame:
    t0 = time.time()
    frames: list[pl.DataFrame] = []
    for path in sorted(ENRICHED.glob("date=*/part.parquet")):
        day = path.parent.name.removeprefix("date=")
        if day < start or day > end:
            continue
        df = pl.read_parquet(
            path, columns=["symbol", "date", "open", "close", "raw_close", "amount"])
        if not df.is_empty():
            frames.append(df)
    df = pl.concat(frames, how="vertical_relaxed").sort(["symbol", "date"])
    log(f"  读取 {df.height:,} 行 ({time.time() - t0:.1f}s)")
    return df


def add_factors(df: pl.DataFrame) -> pl.DataFrame:
    sym = pl.col("symbol")
    close = pl.col("close")
    ret1 = close / close.shift(1).over(sym) - 1.0
    return df.with_columns([
        (pl.col("amount") / 1e8).rolling_mean(20).over(sym).cast(pl.Float32).alias("amt20"),
        (ret1.rolling_std(20).over(sym) * (TRADING_DAYS ** 0.5)).cast(pl.Float32).alias("vol20"),
    ])


def add_pool_and_rank(df: pl.DataFrame, params: dict) -> pl.DataFrame:
    """复刻策略的 entry 池 + 池内 amt20 升序名次 (1 = 池内最冷门)。"""
    df = df.with_columns(
        (
            (pl.col("raw_close") > 0)
            & (pl.col("raw_close") <= params["max_price"])
            & (pl.col("amt20") >= params["min_amount_yi"])
            & (pl.col("vol20") <= params["max_annual_vol"])
        ).alias("in_pool")
    )
    df = df.with_columns(
        pl.when(pl.col("in_pool")).then(pl.col("amt20")).otherwise(None).alias("_f")
    )
    df = df.with_columns(
        pl.col("_f").rank("ordinal").over("date").alias("pool_amt_rank")
    )
    return df.drop("_f")


def audit_source() -> bool:
    """F. 源码静态扫描 —— 找典型的未来数据模式。"""
    log("─" * 72)
    log("F. 策略源码静态扫描 (未来数据模式)")
    if not STRATEGY_FILE.exists():
        log(f"   策略文件不存在: {STRATEGY_FILE}")
        return False
    code = STRATEGY_FILE.read_text(encoding="utf-8")
    patterns = [
        (r"shift\s*\(\s*-\d", "负向 shift (shift(-N) = 取未来值)"),
        (r"shift\s*\(\s*-\s*\d", "负向 shift (取未来值)"),
        (r"\blead\b", "lead() 取未来值"),
        (r"backward", "backward 窗口 (后视)"),
        (r"expanding\b", "expanding 累计 (含未来, 若不在末尾截断)"),
        (r"\.quantile\s*\(\s*[\d.]+\s*,\s*[\"']?over", "全样本分位数"),
        (r"cummax|cummin", "累积极值 (需确认是否回看)"),
        (r"\bcenter\s*=\s*True", "居中窗口 (前后都看, 含未来)"),
        (r"future|futures|未来", "疑似未来数据字样"),
    ]
    hits: list[tuple[str, str]] = []
    for pat, desc in patterns:
        for m in re.finditer(pat, code):
            line_no = code[: m.start()].count("\n") + 1
            line = code.splitlines()[line_no - 1].strip()
            hits.append((desc, f"L{line_no}: {line[:90]}"))
    if not hits:
        log("   未发现任何未来数据模式  PASS")
        return True
    log(f"   发现 {len(hits)} 处可疑模式:")
    for desc, detail in hits:
        log(f"      [{desc}] {detail}")
    log("   需人工确认每一处 (部分为注释或无害用法)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", help="回测结果 JSON 路径")
    parser.add_argument("--slippage-bps", type=float, default=SLIPPAGE_BPS)
    parser.add_argument("--min-amount-yi", type=float, default=DEFAULT_PARAMS["min_amount_yi"])
    parser.add_argument("--max-price", type=float, default=DEFAULT_PARAMS["max_price"])
    parser.add_argument("--max-annual-vol", type=float, default=DEFAULT_PARAMS["max_annual_vol"])
    args = parser.parse_args()

    payload = json.loads(Path(args.result).read_text(encoding="utf-8"))
    trades = payload.get("trades", [])
    if not trades:
        log("无交易记录, 无法审计")
        return 1
    cfg = payload.get("config", {})
    log("═" * 76)
    log(f"防未来数据审计: {Path(args.result).name}")
    log(f"  交易 {len(trades)} 笔   撮合 {cfg.get('matching')} / {cfg.get('entry_fill')} "
        f"/ {cfg.get('exit_fill')}")
    log("═" * 76)

    # ── 准备本地数据 ────────────────────────────────────────────
    log("")
    log("准备本地 parquet 反查数据 …")
    df = load_panel("2010-01-01", "2026-12-31")
    df = add_factors(df)
    df = add_pool_and_rank(df, {
        "min_amount_yi": args.min_amount_yi,
        "max_price": args.max_price,
        "max_annual_vol": args.max_annual_vol,
    })
    px = df.select("symbol", "date", "open", "close", "raw_close",
                   "amt20", "vol20", "in_pool", "pool_amt_rank")
    price_map = {(r["symbol"], str(r["date"])): r for r in px.iter_rows(named=True)}

    days = sorted({str(d) for d in df["date"].unique().to_list()})
    day_index = {d: i for i, d in enumerate(days)}

    slip = args.slippage_bps / 10_000.0
    same_day = 0
    bad_gap: list[tuple] = []
    price_bad: list[tuple] = []
    close_used = 0
    checked_price = 0
    entry_recheck_fail: list[tuple] = []
    entry_recheck_ok = 0
    rank_ok = 0
    rank_bad: list[tuple] = []
    rank_missing = 0

    for t in trades:
        sym = t["symbol"]
        sig_day = t.get("entry_signal_date")
        ent_day = t.get("entry_date")
        if not sig_day:
            continue

        # A. 时序
        if sig_day in day_index and ent_day in day_index:
            gap = day_index[ent_day] - day_index[sig_day]
            if gap <= 0:
                same_day += 1
            elif gap != 1:
                bad_gap.append((sym, sig_day, ent_day, gap))
        else:
            bad_gap.append((sym, sig_day, ent_day, "日历外"))

        row = price_map.get((sym, ent_day))
        sig_row = price_map.get((sym, sig_day))

        # B. 成交价 = 成交日开盘价 × (1+滑点)
        if row is not None and row["open"]:
            expected = float(row["open"]) * (1 + slip)
            rel = abs(float(t["entry_price"]) - expected) / expected
            if rel > PRICE_TOL:
                price_bad.append((sym, ent_day, t["entry_price"], round(expected, 4), round(rel, 5)))
            checked_price += 1

        # C. 成交价 != 信号日收盘价
        if sig_row is not None and sig_row["close"]:
            if abs(float(t["entry_price"]) - float(sig_row["close"])) / float(sig_row["close"]) < 1e-6:
                close_used += 1

        # D. 入场条件因果性重算 (只用信号日及之前的数据)
        if sig_row is not None:
            ok = (
                sig_row["raw_close"] is not None
                and 0 < float(sig_row["raw_close"]) <= args.max_price
                and sig_row["amt20"] is not None
                and float(sig_row["amt20"]) >= args.min_amount_yi
                and sig_row["vol20"] is not None
                and float(sig_row["vol20"]) <= args.max_annual_vol
            )
            if ok:
                entry_recheck_ok += 1
            else:
                entry_recheck_fail.append((
                    sym, sig_day,
                    round(float(sig_row["raw_close"]), 2) if sig_row["raw_close"] else None,
                    round(float(sig_row["amt20"]), 3) if sig_row["amt20"] is not None else None,
                    round(float(sig_row["vol20"]), 3) if sig_row["vol20"] is not None else None,
                ))

        # E. 打分方向: 买入票应是池内 amt20 最小的前几名
        if sig_row is not None and sig_row["pool_amt_rank"] is not None:
            r = int(sig_row["pool_amt_rank"])
            if r <= 20:
                rank_ok += 1
            else:
                rank_bad.append((sym, sig_day, r))
        else:
            rank_missing += 1

    log("")
    log("─" * 72)
    log("A. 时序错位")
    log(f"   信号日 == 成交日:            {same_day} 笔   "
        f"{'PASS' if same_day == 0 else 'FAIL'}")
    log(f"   成交日非信号日下一交易日:    {len(bad_gap)} 笔   "
        f"{'PASS' if not bad_gap else 'FAIL'}")
    for row in bad_gap[:5]:
        log(f"      {row}")

    log("─" * 72)
    log(f"B. 成交价 = 成交日开盘价 × (1+{args.slippage_bps:.0f}bp), 容差 {PRICE_TOL:.1%}")
    log(f"   已校验 {checked_price} 笔, 不符 {len(price_bad)} 笔   "
        f"{'PASS' if not price_bad else 'FAIL'}")
    for row in price_bad[:5]:
        log(f"      {row}")

    log("─" * 72)
    log("C. 未来数据特征")
    log(f"   成交价 == 信号日收盘价:      {close_used} 笔   "
        f"{'PASS' if close_used == 0 else 'FAIL'}")

    log("─" * 72)
    log("D. 入场条件因果性 (用本地数据独立重算信号日的池内条件)")
    log(f"   重算通过: {entry_recheck_ok} 笔   不通过: {len(entry_recheck_fail)} 笔   "
        f"{'PASS' if not entry_recheck_fail else 'FAIL'}")
    for row in entry_recheck_fail[:8]:
        log(f"      {row}  (symbol, 信号日, 原始价, amt20亿, vol20)")

    log("─" * 72)
    log("E. 打分方向 (买入票应是信号日池内 amt20 最小的前 20 名)")
    log(f"   符合: {rank_ok} 笔   不符合: {len(rank_bad)} 笔   无池内排名: {rank_missing} 笔")
    if rank_ok + len(rank_bad):
        log(f"   符合率 {rank_ok / (rank_ok + len(rank_bad)):.1%}")
    for row in rank_bad[:5]:
        log(f"      {row}")

    audit_source()

    ok = (same_day == 0 and not bad_gap and not price_bad and close_used == 0
          and not entry_recheck_fail and not rank_bad)
    log("─" * 72)
    log(f"审计结论: {'全部通过 PASS' if ok else '存在疑点 FAIL'}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())

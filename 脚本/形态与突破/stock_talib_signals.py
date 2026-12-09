"""股票级形态信号生成 —— 全市场 TA-Lib CDL* 边沿触发 + 9 种入场信号形态。

背景
----
2023 年版 (`.tmp_nested_git/quantmind.git` @ `26e0ed3`) 在 Strategy Lab 里给了
4 个形态模板, 但**没有**任何实证回测产物 —— 只有引擎代码、API、前端面板和
合成数据测试。所以"2023 年那个回测回报很高的形态突破策略"在本仓**不可复现**:
Strategy Lab (`ctx.pattern_entry` / `pattern_scan` / `pattern_exit`) 那一层
从未迁移过来。

本脚本把 2023 年版的**形态识别逻辑**搬进本仓, 在**个股**层面全市场生成
信号, 作为自建回测引擎 (脚本/形态与突破/backtest_talib_stocks.py) 的输入。

## 时点口径 (与 2023 年版一致)

    T 日**收盘后**识别形态 → T+1 交易日**收盘**成交 → 持仓吃到 bar [T+1, T+2]

本脚本产出的每一行都是 "T 日收盘成立" 的信号, 回测引擎按 T+1 开盘或收盘
成交 (引擎参数可选), 两种口径都不含未来数据。

## 边沿触发 (关键)

TA-Lib CDL* 是**状态型**信号: 形态持续成立时连续返回 ±100。必须做
False→True 的**边沿触发**, 否则会在形态持续期内每天重复建仓。
2023 年版就是边沿触发; 本脚本沿用。

## 输出

`reports/pattern_events/stock_talib_signals.parquet`
    symbol, date, kind (standard|entry), pattern, direction
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.detectors.talib_std import (  # noqa: E402
    ENTRY_SIGNAL_PATTERNS,
    STANDARD_PATTERNS,
    _TALIB_AVAILABLE,
    tl,
)

DATA = ROOT / "external" / "tick-stock-panel" / "data" / "kline_daily_enriched"

# 形态 key → 中文名 (从注册表取)
NAME_BY_KEY = {k: n for k, n, _f, _d in STANDARD_PATTERNS}
NAME_BY_KEY.update({k: n for k, n, _d in ENTRY_SIGNAL_PATTERNS})
DIR_BY_KEY = {k: d for k, _n, _f, d in STANDARD_PATTERNS}
DIR_BY_KEY.update({k: d for k, _n, d in ENTRY_SIGNAL_PATTERNS})


def _sma(values: np.ndarray, period: int) -> np.ndarray:
    """移动平均 —— **必须**用 Polars 的 rolling_mean, 不能用 numpy cumsum。

    原因: 两种实现的浮点累加顺序不同, 在"均线几乎相等"的边界根上会给出
    相反的大小关系 —— 实测 `ma_bull_alignment` 因此有 27/79130 根不一致
    (ma10 与 ma20 差 1e-15)。backend 的权威实现是 Polars 表达式, 所以这里
    必须逐位对齐 Polars 的算法。
    """
    s = pl.Series(values)
    return s.rolling_mean(period).to_numpy()


def entry_signal_flags(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    v: np.ndarray, amount: np.ndarray,
) -> dict[str, np.ndarray]:
    """9 种入场信号形态的逐根判定。

    ⚠️ 本实现与 backend (`app/indicators/patterns.py`) 的 Polars 表达式**逐根
    等价** —— 由 `脚本/形态与突破/crosscheck_entry_signals.py` 在全市场抽样
    上校验 (不一致率必须为 0)。

    踩过的坑 (都曾导致不一致):
      - `breakout_ma` 的"前一日在 MA20 之下"用的是 **前收盘价** (close[-1])
        而非前一根 K 线的收盘 (close[-2]); 且 MA20 也要用**前一根的 MA20**
        (ma20.shift(1)), 而不是当日的 ma20。
      - `platform_breakout` / `turtle_trade` 的窗口上沿是
        `high.shift(1).rolling_max(20)` —— **前 20 根 (不含当日)** 的最高价,
        不是前 21 根; 平台的"横盘"判定用的是**前 19 根收盘**的最高价
        (`close.shift(1).rolling_max(19)`), 与上沿**不同长度**。
      - 量比分母是 `volume.shift(1).rolling_mean(5)` —— **不含当日**的 5 日均量。
      - 涨跌幅以**前收盘**为基准, 且前收盘缺失时按 0 处理 (⇒ 涨跌幅 0 ⇒ 不成立)。

    判定全部只用截至当根 K 线的数据 —— 不含未来函数。
    """
    n = c.size
    out = {k: np.zeros(n, dtype=bool) for k, _n, _d in ENTRY_SIGNAL_PATTERNS}
    if n < 21:
        return out

    # 前收盘 (首行为 NaN → 后续按 0 处理)
    prev_close = np.concatenate(([np.nan], c[:-1]))
    prev_close_safe = np.where(np.isnan(prev_close), 0.0, prev_close)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_change = np.where(prev_close_safe > 0,
                              (c - prev_close_safe) / prev_close_safe * 100.0, 0.0)
        drop_pct = np.where(prev_close_safe > 0,
                            (prev_close_safe - c) / prev_close_safe * 100.0, 0.0)
    intraday_pct = np.where(o != 0, (c - o) / o * 100.0, 0.0)

    # 量比: 分母 = volume.shift(1).rolling_mean(5) (不含当日)
    vol_base = np.full(n, np.nan)
    if n >= 6:
        # shift(1) 后取 5 根均值 → 原序列的 [i-5, i-1]
        shifted = np.concatenate(([np.nan], v[:-1]))
        vb = _sma(shifted, 5)
        vol_base[1:] = vb[1:]
    vol_ratio = np.where(vol_base > 0, v / np.where(vol_base > 0, vol_base, 1.0), np.nan)

    # 均线: rolling_mean 口径 (窗口未满 → NaN)
    ma5 = _sma(c, 5)
    ma10 = _sma(c, 10)
    ma20 = _sma(c, 20)
    ma250 = _sma(c, 250)
    # MA20 的前一根 (breakout_ma 用)
    ma20_prev = np.concatenate(([np.nan], ma20[:-1]))

    # vol_ma5 (含当日) —— high_tight_flag 用
    vol_ma5 = _sma(v, 5)

    # 唐奇安上轨: high.shift(1).rolling_max(20) —— 前 20 根 (不含当日) 最高价
    upper20 = np.full(n, np.nan)
    if n >= 21:
        shifted_h = np.concatenate(([np.nan], h[:-1]))
        up = pl.Series(shifted_h).rolling_max(20).to_numpy()
        upper20[1:] = up[1:]
    # 平台横盘判定用: close.shift(1).rolling_max(19) —— 前 19 根收盘最高价
    flat_max19 = np.full(n, np.nan)
    if n >= 20:
        shifted_c = np.concatenate(([np.nan], c[:-1]))
        fm = pl.Series(shifted_c).rolling_max(19).to_numpy()
        flat_max19[1:] = fm[1:]

    # 低位区间: close.rolling_min(60) / rolling_max(60) —— **含当日**
    low60 = pl.Series(c).rolling_min(60).to_numpy()
    high60 = pl.Series(c).rolling_max(60).to_numpy()
    span = high60 - low60
    pos60 = np.where(span > 0, (c - low60) / np.where(span > 0, span, 1.0), 0.5)

    # 已收盘 K 线根数 (历史长度门槛)
    bar_count = np.arange(1, n + 1, dtype=float)

    # 1) 放量上涨: 涨跌幅≥2% 且 收阳 且 量比≥2 且 成交额≥2亿
    out["volume_surge_up"] = (
        (pct_change >= 2.0) & (c >= o) & (vol_ratio >= 2.0) & (amount >= 2e8)
    )
    # 2) 均线多头: MA5 > MA10 > MA20 且 收盘站上 MA20
    out["ma_bull_alignment"] = (ma5 > ma10) & (ma10 > ma20) & (c > ma20)
    # 3) 突破均线: 收盘上穿 MA20 (前收盘 ≤ 前一根 MA20) 且量能放大
    out["breakout_ma"] = (
        (c > ma20) & (prev_close_safe <= ma20_prev) & (vol_ratio >= 1.5)
    )
    # 4) 突破平台: 20 日横盘后放量突破上沿
    out["platform_breakout"] = (
        (c > upper20) & (vol_ratio >= 1.5) & (flat_max19 <= upper20 * 1.02)
        & (bar_count >= 22)
    )
    # 5) 回踩年线: 最低价回踩 MA250 (2% 容差) 后收阳并站上 MA250
    out["backtrace_ma250"] = (l <= ma250 * 1.02) & (c > o) & (c > ma250)
    # 6) 低位回调上涨: 60 日区间低位 (≤35%) 后放量收阳
    out["low_backtrace_increase"] = (
        (pos60 <= 0.35) & (c > o) & (vol_ratio >= 1.5)
    )
    # 7) 海龟交易法则: 突破 20 日唐奇安上轨
    out["turtle_trade"] = (c > upper20) & (c > o) & (vol_ratio >= 1.2)
    # 8) 高位紧旗: 连续 3 日涨停后缩量
    limit_up = intraday_pct >= 9.8
    three_up = np.zeros(n, dtype=bool)
    if n >= 3:
        three_up[2:] = limit_up[:-2] & limit_up[1:-1] & limit_up[2:]
    out["high_tight_flag"] = (
        three_up & np.isfinite(vol_ma5) & (vol_ma5 > 0) & (v < vol_ma5 * 0.6)
    )
    # 9) 放量跌停: 跌停且成交量较 5 日均量放大 2 倍以上
    out["climax_limitdown"] = (
        (drop_pct >= 9.8) & (c <= l * 1.001) & (vol_base > 0) & (v >= vol_base * 2)
    )
    # 历史长度门槛: 不足 21 根历史的一律不判定
    history_ok = bar_count >= 21
    return {k: (m & history_ok) for k, m in out.items()}


def edge_trigger(mask: np.ndarray) -> np.ndarray:
    """边沿触发: 只保留 False→True 的那一次 True。"""
    prev = np.concatenate(([False], mask[:-1]))
    return mask & (~prev)


def process_symbol(g: pl.DataFrame, keys: set[str] | None) -> list[dict]:
    o = g["open"].to_numpy().astype(float)
    h = g["high"].to_numpy().astype(float)
    l = g["low"].to_numpy().astype(float)
    c = g["close"].to_numpy().astype(float)
    v = g["volume"].to_numpy().astype(float)
    amt = g["amount"].to_numpy().astype(float) if "amount" in g.columns else c * v
    dates = g["date"].to_list()
    sym = g["symbol"][0]
    rows: list[dict] = []

    # ── 标准形态 (TA-Lib CDL*) ──
    if _TALIB_AVAILABLE:
        for key, _name, func_name, direction in STANDARD_PATTERNS:
            if keys and key not in keys:
                continue
            fn = getattr(tl, func_name, None)
            if fn is None:
                continue
            try:
                raw = fn(o, h, l, c)
            except Exception:  # noqa: BLE001 — 单个形态异常不影响整体
                continue
            if raw is None or raw.size == 0:
                continue
            hit = edge_trigger(raw != 0)
            idx = np.nonzero(hit)[0]
            for i in idx:
                rows.append({
                    "symbol": sym, "date": dates[int(i)], "kind": "standard",
                    "pattern": key, "direction": direction,
                    "strength": int(raw[int(i)]),
                })

    # ── 入场信号形态 ──
    entry_keys = set(k for k, _n, _d in ENTRY_SIGNAL_PATTERNS)
    if keys:
        entry_keys &= keys
    if entry_keys:
        flags = entry_signal_flags(o, h, l, c, v, amt)
        for key, mask in flags.items():
            if key not in entry_keys:
                continue
            for i in np.nonzero(edge_trigger(mask))[0]:
                rows.append({
                    "symbol": sym, "date": dates[int(i)], "kind": "entry",
                    "pattern": key, "direction": "bullish",
                    "strength": 100,
                })
    return rows


def load_all(start_str: str, syms: list[str]) -> pl.DataFrame:
    """一次性读入 (指定标的, 起始日期之后) 的全部日K。

    ⚠️ 必须**一次读完**再逐标的处理 —— 早先的写法是每处理一只股票就重新
    glob 一遍全部分区并读入 (2900 个分区), 487 只股票要读 140 万次分区,
    实测慢到跑不出来。现在改成读一次、分组处理。
    """
    import glob
    frames = []
    for path in sorted(glob.glob(str(DATA / "date=*" / "part.parquet"))):
        d = path.split("date=")[1].split("/")[0]
        if d < start_str:
            continue
        frames.append(pl.scan_parquet(path).filter(
            pl.col("symbol").is_in(syms)).select([
                "symbol", "date", "open", "high", "low", "close",
                "volume", "amount"]).collect())
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed").sort(["symbol", "date"])


def _worker(task):
    syms, start_str, keys = task
    df = load_all(start_str, syms)
    if df.is_empty():
        return []
    rows: list[dict] = []
    # 按 symbol 分组 (一次 group_by, 不做逐标的 filter —— 后者是 O(n×m))
    for sym, g in df.group_by("symbol", maintain_order=True):
        if g.height < 21:
            continue
        try:
            rows.extend(process_symbol(g, keys))
        except Exception as exc:  # noqa: BLE001
            print(f"  [worker] {sym}: {type(exc).__name__}: {exc}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--workers", type=int, default=1,
                    help="并行进程数 (已知 macOS 上 multiprocessing 死锁, "
                         "建议用 shell 分片并行 + --offset/--limit)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keys", default=None, help="逗号分隔的形态 key 白名单")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not _TALIB_AVAILABLE:
        print("⚠️ TA-Lib 不可用 —— 仅能产出 9 种入场信号形态")
    keys = set(args.keys.split(",")) if args.keys else None

    t0 = time.time()
    # 收集全部股票代码 —— 只读**每个分区的 symbol 列** (parquet 列裁剪,
    # 不读 OHLCV)。但仍要打开 2900 个分区, 所以这里只做一次, 各分片复用。
    import glob
    all_syms: set[str] = set()
    for path in sorted(glob.glob(str(DATA / "date=*" / "part.parquet"))):
        d = path.split("date=")[1].split("/")[0]
        if d < args.start:
            continue
        all_syms |= set(pl.read_parquet(path, columns=["symbol"])["symbol"].to_list())
    syms = sorted(all_syms)
    if args.offset:
        syms = syms[args.offset:]
    if args.limit:
        syms = syms[:args.limit]
    print(f"标的 {len(syms)} 只, 起始 {args.start}", flush=True)

    all_rows: list[dict] = []
    if args.workers > 1:
        import multiprocessing as mp
        n_w = min(args.workers, len(syms))
        chunk = max(1, len(syms) // (n_w * 2))
        tasks = [(syms[i:i + chunk], args.start, keys)
                 for i in range(0, len(syms), chunk)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            for done, rows in enumerate(pool.imap_unordered(_worker, tasks), 1):
                all_rows.extend(rows)
                if done % 5 == 0 or done == len(tasks):
                    print(f"  块 {done}/{len(tasks)}, 信号 {len(all_rows)}, "
                          f"{time.time()-t0:.0f}s", flush=True)
    else:
        # 单进程: 一次读完整个分片, 再逐标的处理
        df = load_all(args.start, syms)
        print(f"  读入 {df.height} 行, {df['symbol'].n_unique()} 只, "
              f"{time.time()-t0:.0f}s", flush=True)
        for i, (sym, g) in enumerate(df.group_by("symbol", maintain_order=True)):
            if g.height < 21:
                continue
            try:
                all_rows.extend(process_symbol(g, keys))
            except Exception as exc:  # noqa: BLE001
                print(f"  {sym}: {type(exc).__name__}: {exc}", flush=True)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(syms)}, 信号 {len(all_rows)}, "
                      f"{time.time()-t0:.0f}s", flush=True)

    res = pl.DataFrame(all_rows) if all_rows else pl.DataFrame(schema={
        "symbol": pl.Utf8, "date": pl.Date, "kind": pl.Utf8,
        "pattern": pl.Utf8, "direction": pl.Utf8, "strength": pl.Int64})
    print(f"\n完成 {time.time()-t0:.0f}s, 信号 {res.height} 条")
    if not res.is_empty():
        print(res.group_by(["kind", "direction"]).agg(pl.len().alias("n")))

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / "stock_talib_signals.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(out)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()

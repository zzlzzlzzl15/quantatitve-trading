"""Donchian / 海龟式突破在**个股**上的检验 —— 带正确的超额口径。

## 为什么要有这个

板块层面测完 Donchian 后, 原始收益看着不错 (+1.004%/10日), 但**超额是负的**
(-0.125%): 板块平均本身 10 日涨 +0.579%, Donchian 只是系统性地做空。

所以真正要问的是: **在个股上, Donchian 突破能不能选出跑赢全市场的股票?**

## 超额口径 (关键)

    超额_i = 个股突破后的 10 日收益 − 同一天**全市场**股票的平均 10 日收益

不能减去"板块平均" —— 因为选股是选板块内的股票, 基准必须是**全市场股票池**
(与 `sector_rotation_study` 里板块层面的口径不同)。

## 检测规则 (全部无未来数据, 零延迟)

    做多: close[t] > max(high[t-N .. t-1])     Donchian 上轨, 只含过去
    做空: close[t] < min(low[t-M .. t-1])      Donchian 下轨
    过滤: N 日动量为负则不做多 (海龟原版)

入场 T 日收盘确认 → T+1 开盘买入 → 持 H 日 T+1+H 收盘卖。

## 输出

`reports/pattern_events/donchian_stock_study.parquet`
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

from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)

DATA = ROOT / "external" / "tick-stock-panel" / "data"
FEE_BUY = 0.0003 + 0.0005
FEE_SELL = 0.0008 + 0.0005
HORIZONS = (5, 10, 20, 40)


def roll_max(a: np.ndarray, w: int) -> np.ndarray:
    out = np.full(a.size, np.nan)
    if a.size >= w:
        # 用 pandas 的 rolling(窗口含当日) 然后 shift(1) → 只含过去
        import pandas as pd
        out = pd.Series(a).rolling(w, min_periods=w).max().shift(1).to_numpy()
    return out


def roll_min(a: np.ndarray, w: int) -> np.ndarray:
    out = np.full(a.size, np.nan)
    if a.size >= w:
        import pandas as pd
        out = pd.Series(a).rolling(w, min_periods=w).min().shift(1).to_numpy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--up", type=int, default=55)
    ap.add_argument("--dn", type=int, default=20)
    ap.add_argument("--mom", type=int, default=60)
    ap.add_argument("--min-amount20", type=float, default=5e7)
    ap.add_argument("--max-price", type=float, default=50.0)
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/donchian_stock_study.parquet"))
    args = ap.parse_args()
    t0 = time.time()

    import glob
    print("加载个股日K ...", flush=True)
    frames = []
    for p in sorted(glob.glob(str(DATA / "kline_daily_enriched" / "date=*" / "part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < args.start:
            continue
        frames.append(pl.scan_parquet(p).select([
            "symbol", "date", "open", "high", "low", "close", "volume",
            "amount", "raw_close"]).collect())
    df = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("date").cast(pl.Utf8).str.to_date()).sort(["symbol", "date"])
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))
    print(f"  {df.height} 行 / {df['symbol'].n_unique()} 只 ({time.time()-t0:.0f}s)",
          flush=True)

    # 前瞻收益 (T+1 开盘买 → T+1+H 收盘卖, 扣成本)
    print("计算前瞻收益与全市场基准 ...", flush=True)
    df = df.with_columns(*[
        (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE_SELL * 2) - 1)
        .alias(f"fwd_{h}") for h in HORIZONS])
    bench = df.group_by("date").agg([pl.col(f"fwd_{h}").mean().alias(f"bench_{h}")
                                     for h in HORIZONS])
    df = df.join(bench, on="date", how="left")
    for h in HORIZONS:
        df = df.with_columns((pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))

    print("检测 Donchian 突破 ...", flush=True)
    rows = []
    for sym, g in df.group_by("symbol"):
        c = g["close"].to_numpy().astype(float)
        hh = g["high"].to_numpy().astype(float)
        ll = g["low"].to_numpy().astype(float)
        amt = g["amount"].to_numpy().astype(float)
        n = c.size
        if n < max(args.up, args.dn) + args.mom + 10:
            continue
        up = roll_max(hh, args.up)
        dn = roll_min(ll, args.dn)
        import pandas as pd
        mom = np.full(n, np.nan)
        if args.mom > 0:
            mom[args.mom:] = c[args.mom:] / c[:-args.mom] - 1.0
        amt20 = pd.Series(amt).rolling(20, min_periods=10).mean().to_numpy()
        dts = g["date"].to_list()
        for i in range(max(args.up, args.dn) + 1, n):
            # ⚠️ 通道必须用 up[i]/dn[i] —— roll_max/roll_min 内部已经 shift(1),
            #    即 up[i] = 过去 w 根的最高 (不含当日)。若再用 up[i-1], 通道
            #    会变成过去 w-1 根 (把昨天也排除了), 白白滞后一根 K 线。
            if not np.isfinite(up[i]) or not np.isfinite(dn[i]):
                continue
            brk_up = c[i] > up[i]
            brk_dn = c[i] < dn[i]
            if not (brk_up or brk_dn):
                continue
            if brk_up and args.mom > 0 and np.isfinite(mom[i]) and mom[i] < 0:
                continue
            if not np.isfinite(amt20[i]) or amt20[i] < args.min_amount20:
                continue
            rec = {"symbol": sym, "date": dts[i],
                   "direction": "bullish" if brk_up else "bearish",
                   "close": float(c[i]), "upper": float(up[i]),
                   "lower": float(dn[i]),
                   "mom": float(mom[i]) if np.isfinite(mom[i]) else None}
            for h in HORIZONS:
                for pre in ("fwd", "ex"):
                    v = g[f"{pre}_{h}"][i]
                    rec[f"{pre}_{h}"] = float(v) if v == v else None
            rows.append(rec)

    out = pl.DataFrame(rows) if rows else pl.DataFrame()
    if out.is_empty():
        print("无信号")
        return 1
    print(f"\n信号 {out.height} 条 ({time.time()-t0:.0f}s)", flush=True)

    out = out.with_columns(pl.col("date").dt.year().alias("y"))
    print("\n=== 个股 Donchian 突破: 原始 vs 超额 (对全市场股票均��) ===")
    for h in (5, 10, 20, 40):
        print(f"\n  H = {h} 日")
        for name, cond in [
            ("全做多", pl.col("direction") == "bullish"),
            ("全做空", pl.col("direction") == "bearish"),
            ("多空都做", pl.lit(True)),
        ]:
            g = out.filter(cond)
            ex = g[f"ex_{h}"].drop_nulls().to_numpy().astype(float)
            raw = g[f"fwd_{h}"].drop_nulls().to_numpy().astype(float)
            if len(ex) < 100:
                continue
            t = ex.mean() / (ex.std(ddof=1) / len(ex) ** 0.5) if ex.std(ddof=1) > 0 else 0
            yr = g.group_by("y").agg(pl.col(f"ex_{h}").mean().alias("m"))
            ym = {int(r["y"]): r["m"] for r in yr.iter_rows(named=True)
                  if r["m"] is not None}
            pos = sum(1 for v in ym.values() if v > 0)
            chk = check_remove_best_year(ym, label=name)
            print(f"    {name:<8} n={len(ex):>7} 原始 {raw.mean():+.3%} | "
                  f"超额 {ex.mean():+.3%} t={t:+6.2f} 逐年 {pos}/{len(ym)}")
            print(f"        {format_check(chk)}")

    out.write_parquet(args.out)
    print(f"\n已保存 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

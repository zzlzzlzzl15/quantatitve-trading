"""网格突破 (Grid Breakout) 检验 —— 用户提出的第二个方案。

## 什么是网格突破

不做"形态辨识", 而是在**价格网格**上检测突破:

    网格间距 Δ (例如 3%)
    上轨 U(t) = 上一根 K 线所在网格的最高点 + Δ
    下轨 L(t) = 上一根 K 线所在网格的最低点 − Δ
    突破: close[t] > U(t) 或 close[t] < L(t)

与 Donchian 的区别:
- Donchian: 突破过去 N 日最高/最低 (**回看型**, 窗口固定)
- 网格:   突破**离现价最近的网格边界** (**自适应型**, 间距固定)

网格的优点: 通道宽度随波动自适应, 在低波动期收窄、高波动期放宽;
且**完全不需要辨识任何几何形态**, 也没有枢轴确认滞后。

## 与现有检测器对比 (用户关心的三个点)

| | 几何形态颈线突破 | Donchian | 网格突破 |
|---|---|---|---|
| 需要辨识几何形状 | 是 | 否 | 否 |
| 枢轴确认滞后 | 有 | 无 | 无 |
| 入场滞后 | 有 (double_bottom 中位 30 天) | 无 | 无 |
| 通道宽度 | 形态定 | 固定 N 日 | **随波动自适应** |

## 超额口径

    超额_i = 个股突破后 H 日收益 − 同一天全市场股票平均 H 日收益

## 输出

`reports/pattern_events/grid_breakout_study.parquet`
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
FEE_SELL = 0.0008 + 0.0005
HORIZONS = (5, 10, 20, 40)


def grid_bounds(c: np.ndarray, step: float, lookback: int):
    """网格上下轨。

    对每根 K 线: 找到**前一根** K 线收盘价所在的网格格子的上下边界,
    再向外扩一格 (step)。
      格子边界 = step 的整数倍
      下轨 = floor(prev_close/step)*step − step
      上轨 = ceil(prev_close/step)*step + step
    """
    n = c.size
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    if n < 2:
        return up, dn
    pc = c[:-1]
    lo_g = np.floor(pc / step) * step
    hi_g = np.ceil(pc / step) * step
    dn[1:] = lo_g - step
    up[1:] = hi_g + step
    return up, dn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--steps", default="0.02,0.03,0.05",
                    help="网格间距列表 (逗号分隔)")
    ap.add_argument("--mom", type=int, default=60)
    ap.add_argument("--min-amount20", type=float, default=5e7)
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/grid_breakout_study.parquet"))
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
            "amount"]).collect())
    df = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("date").cast(pl.Utf8).str.to_date()).sort(["symbol", "date"])
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))
    print(f"  {df.height} 行 / {df['symbol'].n_unique()} 只 ({time.time()-t0:.0f}s)",
          flush=True)

    df = df.with_columns(*[
        (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE_SELL * 2) - 1)
        .alias(f"fwd_{h}") for h in HORIZONS])
    bench = df.group_by("date").agg([pl.col(f"fwd_{h}").mean().alias(f"bench_{h}")
                                     for h in HORIZONS])
    df = df.join(bench, on="date", how="left")
    for h in HORIZONS:
        df = df.with_columns((pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))

    import pandas as pd
    all_rows = []
    for step in [float(x) for x in args.steps.split(",")]:
        print(f"\n检测网格突破 (间距 {step:.0%}) ...", flush=True)
        rows = []
        for sym, g in df.group_by("symbol"):
            c = g["close"].to_numpy().astype(float)
            amt = g["amount"].to_numpy().astype(float)
            n = c.size
            if n < args.mom + 30:
                continue
            up, dn = grid_bounds(c, step, 0)
            mom = np.full(n, np.nan)
            if args.mom > 0:
                mom[args.mom:] = c[args.mom:] / c[:-args.mom] - 1.0
            amt20 = pd.Series(amt).rolling(20, min_periods=10).mean().to_numpy()
            dts = g["date"].to_list()
            for i in range(2, n):
                # ⚠️ grid_bounds 返回的 up[i]/dn[i] 已经基于**上一根**收盘
                #    (pc = c[:-1] 后错位写入), 即不含当日 → 判定用 [i] 而非 [i-1]。
                #    用 [i-1] 会把通道推到"两天前的网格", 白白滞后一根 K 线。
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
                rec = {"symbol": sym, "date": dts[i], "step": step,
                       "direction": "bullish" if brk_up else "bearish",
                       "close": float(c[i]),
                       "mom": float(mom[i]) if np.isfinite(mom[i]) else None}
                for h in HORIZONS:
                    for pre in ("fwd", "ex"):
                        v = g[f"{pre}_{h}"][i]
                        rec[f"{pre}_{h}"] = (float(v)
                                             if v is not None and v == v else None)
                rows.append(rec)
        print(f"  信号 {len(rows)} 条", flush=True)
        all_rows.extend(rows)

    out = pl.DataFrame(all_rows) if all_rows else pl.DataFrame()
    if out.is_empty():
        print("无信号")
        return 1
    out = out.with_columns(pl.col("date").dt.year().alias("y"))

    print("\n" + "=" * 84)
    print("网格突破: 原始 vs 超额 (对全市场股票均值)")
    print("=" * 84)
    for step in sorted(out["step"].unique().to_list()):
        d = out.filter(pl.col("step") == step)
        print(f"\n  网格间距 {step:.0%}")
        for h in (10, 20):
            for name, cond in [
                ("做多", pl.col("direction") == "bullish"),
                ("做空", pl.col("direction") == "bearish"),
                ("多空都做", pl.lit(True)),
            ]:
                g = d.filter(cond)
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
                print(f"    H={h:<2} {name:<8} n={len(ex):>7} 原始 {raw.mean():+.3%} | "
                      f"超额 {ex.mean():+.3%} t={t:+6.2f} 逐年 {pos}/{len(ym)}")
                print(f"        {format_check(chk)}")

    out.write_parquet(args.out)
    print(f"\n已保存 {args.out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

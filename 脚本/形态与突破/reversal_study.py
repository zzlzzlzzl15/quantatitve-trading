"""反转方向检验 —— A 股唯一有证据支持的方向, 加上退市风险过滤。

## 为什么测这个

本仓 6 条独立证据都指向同一件事: **A 股个股上"追涨"无效, "反转"有效**:

| 证据 | 结论 |
|---|---|
| Donchian 做多突破 | 超额 **-1.25% ~ -4.52%**, 逐年 0/9 |
| 同一批信号**反过来做** | 超额 **+1.25% ~ +4.52%** |
| 板块内追强势股 | 5/5 年跑输板块本身 1.5~2.0pp |
| 因子筛选 | 所有价格类因子 (动量/均线偏离) 样本外崩溃 |
| 股票轮动 11 年 | 短期动量 -83%, 短期反转 -70%~-89% (买超跌踩退市股) |
| qlib ML | 反转信号年化 **-1.15%** (对照: 真实信号 +32.56%) |

**反转有效, 但直接买超跌会踩退市边缘股** —— 这是 `STOCK_ROTATION_BACKTEST.md`
记录的老问题: "20 日跌 60% 的多是 0.5~3 元、连续跌停后退市的票, 买入后卖不出去"。

所以本脚本检验的是: **零延迟超跌识别 (Donchian 下轨突破) + 严格的退市风险过滤
+ 快速止损, 能不能把反转的 alpha 留下来而不踩雷**。

## 信号 (全部无未来数据, 零延迟)

    入场: close[t] < min(low[t-N .. t-1])        跌破 N 日最低 = 超跌
          且 通过全部风险过滤
    出场: 涨过 M 日最高 (反弹结束) / 止损 / 时间止损

## 风险过滤 (关键 —— 这是与"直接买超跌"的区别)

    1. 剔除 ST / *ST (instruments 的 name 前缀)
    2. 剔除连续跌停 (当日跌停 = 卖不出, 风险不可控)
    3. 股价下限 (低价股 = 退市高危)
    4. 流动性下限 (20 日均成交额)
    5. 上市满 1 年 (次新股波动不可控)

## 超额口径

    超额 = 个股 H 日收益 − 同一天全市场股票平均 H 日收益

## 输出

`reports/pattern_events/reversal_study.parquet`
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
FEE = 0.0008 + 0.0005          # 单边卖出成本 (买入对称, 合计往返)
HORIZONS = (5, 10, 20)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--dn", type=int, default=20, help="超跌窗口 N (跌破 N 日最低)")
    ap.add_argument("--up", type=int, default=10, help="反弹结束窗口 M")
    ap.add_argument("--min-price", type=float, default=3.0)
    ap.add_argument("--min-amount20", type=float, default=5e7)
    ap.add_argument("--min-listed-days", type=int, default=250)
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/reversal_study.parquet"))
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
            "amount", "raw_close", "raw_high", "raw_low"]).collect())
    df = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("date").cast(pl.Utf8).str.to_date()).sort(["symbol", "date"])
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))
    print(f"  {df.height} 行 / {df['symbol'].n_unique()} 只 ({time.time()-t0:.0f}s)",
          flush=True)

    # ── ST 名单 (instruments 的 name 含 ST 前缀) ──
    inst = pl.read_parquet(DATA / "instruments" / "part.parquet")
    st_syms = set(inst.filter(
        pl.col("name").str.contains("ST", literal=True))["symbol"].to_list())
    print(f"  ST 标的 {len(st_syms)} 只", flush=True)

    # 上市日期 (次新股过滤)
    listed = dict(zip(inst["symbol"].to_list(),
                      inst["listing_date"].to_list()))

    # ── 前瞻收益 + 全市场基准 ──
    print("计算前瞻收益与基准 ...", flush=True)
    df = df.with_columns(*[
        (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE * 2) - 1)
        .alias(f"fwd_{h}") for h in HORIZONS])
    bench = df.group_by("date").agg([pl.col(f"fwd_{h}").mean().alias(f"bench_{h}")
                                     for h in HORIZONS])
    df = df.join(bench, on="date", how="left")
    for h in HORIZONS:
        df = df.with_columns((pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))

    # ── 逐标的检测超跌信号 ──
    print("检测超跌信号 ...", flush=True)
    import pandas as pd
    rows = []
    for sym, g in df.group_by("symbol"):
        if sym in st_syms:
            continue
        c = g["close"].to_numpy().astype(float)
        hh = g["high"].to_numpy().astype(float)
        ll = g["low"].to_numpy().astype(float)
        rc = g["raw_close"].to_numpy().astype(float)
        amt = g["amount"].to_numpy().astype(float)
        n = c.size
        if n < max(args.dn, args.up) + 60:
            continue
        # Donchian 下轨 (不含当日)
        dn_line = pd.Series(ll).rolling(args.dn, min_periods=args.dn).min().shift(1).to_numpy()
        up_line = pd.Series(hh).rolling(args.up, min_periods=args.up).max().shift(1).to_numpy()
        amt20 = pd.Series(amt).rolling(20, min_periods=10).mean().to_numpy()
        dts = g["date"].to_list()
        ld = listed.get(sym)
        for i in range(max(args.dn, args.up) + 1, n):
            if not np.isfinite(dn_line[i]):
                continue
            if not (c[i] < dn_line[i]):          # 必须跌破 N 日最低
                continue
            if c[i] < args.min_price:            # 低价股 = 退市高危
                continue
            if not np.isfinite(amt20[i]) or amt20[i] < args.min_amount20:
                continue
            # 当日跌停 (卖不出) → 剔除
            if i > 0 and np.isfinite(rc[i]) and np.isfinite(rc[i - 1]) and rc[i - 1] > 0:
                if (rc[i] - rc[i - 1]) / rc[i - 1] * 100 < -9.5:
                    continue
            # 上市不满 1 年 → 剔除
            if ld is not None and dts[i] is not None:
                try:
                    if (dts[i] - ld).days < args.min_listed_days:
                        continue
                except Exception:
                    pass
            rec = {"symbol": sym, "date": dts[i], "close": float(c[i]),
                   "dn_line": float(dn_line[i]),
                   "amt20": float(amt20[i])}
            for h in HORIZONS:
                for pre in ("fwd", "ex"):
                    v = g[f"{pre}_{h}"][i]
                    rec[f"{pre}_{h}"] = (float(v)
                                         if v is not None and v == v else None)
            rows.append(rec)

    out = pl.DataFrame(rows) if rows else pl.DataFrame()
    if out.is_empty():
        print("无信号")
        return 1
    print(f"\n超跌信号 {out.height} 条 ({time.time()-t0:.0f}s)", flush=True)
    out = out.with_columns(pl.col("date").dt.year().alias("y"))

    print("\n=== 反转信号: 原始 vs 超额 (对全市场股票均值) ===")
    for h in HORIZONS:
        ex = out[f"ex_{h}"].drop_nulls().to_numpy().astype(float)
        raw = out[f"fwd_{h}"].drop_nulls().to_numpy().astype(float)
        if len(ex) < 100:
            continue
        t = ex.mean() / (ex.std(ddof=1) / len(ex) ** 0.5) if ex.std(ddof=1) > 0 else 0
        yr = out.group_by("y").agg(pl.col(f"ex_{h}").mean().alias("m"))
        ym = {int(r["y"]): r["m"] for r in yr.iter_rows(named=True) if r["m"] is not None}
        pos = sum(1 for v in ym.values() if v > 0)
        chk = check_remove_best_year(ym, label=f"H={h}")
        print(f"\n  H={h} 日: n={len(ex)} 原始 {raw.mean():+.3%} | "
              f"超额 {ex.mean():+.3%} t={t:+.2f} 逐年 {pos}/{len(ym)}")
        print(f"      {format_check(chk)}")
        print(f"      逐年超额: " + " ".join(f"{y}:{v:+.2%}" for y, v in sorted(ym.items())))

    out.write_parquet(args.out)
    print(f"\n已保存 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

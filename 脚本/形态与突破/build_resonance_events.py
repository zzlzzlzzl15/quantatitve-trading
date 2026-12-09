"""构建三层共振事件表。

## 产出

`reports/pattern_events/resonance_events.parquet` — 每行一个 **(板块, 突破日)** 事件,
带上三层共振的判定与强度:

| 列 | 含义 |
|---|---|
| sector / sector_date | 板块代码 / 板块形态突破日 |
| idx_hit / idx_date | 是否在大盘突破 ±W 内 / 大盘突破日 |
| n_stock | 该板块内同期突破的个股数 |
| stock_syms | 这些个股的代码列表 |
| level | L0(仅板块) / L1(+大盘) / L2(+个股1-2只) / L3(+个股≥3只) |
| fwd_5/10/20/40 | 板块指数自身的前瞻收益 |
| stock_fwd_10_mean | 成分股前瞻 10 日收益的均值(个股视角) |

## 关键设计

**样本不独立**: 一只股票平均属于 14.5 个板块, 同一突破事件会被多个板块事件
重复计数。所以算 t 值时**必须按 (板块, 日期) 聚合**, 不能按个股。

**W 的处理**: W 作为参数, 同时生成多份结果供敏感性分析;
最终取值必须 walk-forward 定, 不能挑最好的。
"""
from __future__ import annotations
import sys

import argparse
import datetime as dt
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
IDX = ROOT / "reports/pattern_events/index_breakouts_v2.parquet"
SEC = ROOT / "reports/pattern_events/sector_breakouts_v2.parquet"
STK = ROOT / "reports/pattern_events/stock_breakouts.parquet"
CONS = ROOT / "external/tick-stock-panel/data/sector_constituents/part.parquet"
SECTOR_DAILY = ROOT / "data/sector_index/daily.parquet"
OUT = ROOT / "reports/pattern_events/resonance_events.parquet"

FEE = 0.0011 + 0.002
HORIZONS = (5, 10, 20, 40)
LO = dt.date(2022, 9, 30)
HI = dt.date(2026, 11, 18)


def load() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    def bottom(path, cols=None):
        d = pl.read_parquet(path, columns=cols)
        return d.filter(
            (pl.col("breakout_date") >= LO) & (pl.col("breakout_date") <= HI)
            & (pl.col("direction") == "bottom")
        )
    return bottom(IDX), bottom(SEC), bottom(STK)


def sector_forward() -> pl.DataFrame:
    """板块指数自身的前瞻收益。"""
    d = pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"}).sort(["symbol", "date"])
    exprs = [
        (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1).alias(f"fwd_{h}")
        for h in HORIZONS
    ]
    return d.with_columns(exprs).select(["symbol", "date", *[f"fwd_{h}" for h in HORIZONS]])


def build(W: int, idx, sec, stk, sec_fwd, ticker2sector) -> pl.DataFrame:
    """对给定的 W 构建共振事件表。"""
    idx_dates = sorted(idx["breakout_date"].unique().to_list())

    def near_idx(d) -> tuple[bool, object]:
        best, gap = False, None
        for x in idx_dates:
            g = abs((d - x).days)
            if g <= W and (gap is None or g < gap):
                best, gap = True, g
        return best, (min(idx_dates, key=lambda x: abs((d - x).days)) if best else None)

    # 个股按 ticker 索引 (去后缀)
    stk = stk.with_columns(pl.col("symbol").str.replace(r"\..*$", "").alias("ticker"))
    by_ticker: dict[str, list] = {}
    for r in stk.select(["ticker", "breakout_date"]).iter_rows(named=True):
        by_ticker.setdefault(r["ticker"], []).append(r["breakout_date"])

    fwd_map = {r["symbol"]: r for r in sec_fwd.iter_rows(named=True)}
    rows = []
    for r in sec.select(["symbol", "breakout_date"]).iter_rows(named=True):
        s, sd = r["symbol"], r["breakout_date"]
        hit, idate = near_idx(sd)
        members = [t for t, ss in ticker2sector.items() if s in ss]
        syms = []
        for t in members:
            for d2 in by_ticker.get(t, ()):
                if abs((d2 - sd).days) <= W:
                    syms.append(t)
                    break
        n = len(set(syms))
        if not hit and n == 0:
            level = "L0"
        elif not hit:
            level = "L0"
        elif n >= 3:
            level = "L3"
        elif n >= 1:
            level = "L2"
        else:
            level = "L1"
        f = fwd_map.get(s)
        rec = {
            "sector": s, "sector_date": sd,
            "idx_hit": hit, "idx_date": idate,
            "n_stock": n, "stock_syms": ",".join(sorted(set(syms))),
            "level": level, "W": W,
        }
        for h in HORIZONS:
            rec[f"fwd_{h}"] = None
        if f is not None:
            for r2 in sec_fwd.filter(pl.col("symbol") == s).iter_rows(named=True):
                if r2["date"] == sd:
                    for h in HORIZONS:
                        rec[f"fwd_{h}"] = r2[f"fwd_{h}"]
                    break
        rows.append(rec)
    return pl.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="0,3,5,10,20",
                    help="逗号分隔的时间窗口 W (天)")
    args = ap.parse_args()
    windows = [int(x) for x in args.windows.split(",") if x.strip()]

    print("加载三层形态事件 ...")
    idx, sec, stk = load()
    print(f"  大盘 {idx.height} | 板块 {sec.height} | 个股 {stk.height}")

    print("加载板块前瞻收益 ...")
    sec_fwd = sector_forward()
    print(f"  {sec_fwd.height} 行")

    print("构建 板块→个股 映射 ...")
    cons = pl.read_parquet(CONS)
    ticker2sector: dict[str, list[str]] = {}
    for r in cons.iter_rows(named=True):
        ticker2sector.setdefault(r["ticker"], []).append(r["sector"])
    print(f"  {len(ticker2sector)} 只个股, {cons['sector'].n_unique()} 个板块")

    frames = []
    for W in windows:
        print(f"\n构建 W={W} 的共振事件表 ...")
        df = build(W, idx, sec, stk, sec_fwd, ticker2sector)
        frames.append(df)
        print(f"  {df.height} 个 (板块, 突破日) 事件")
        for r in df.group_by("level").agg(pl.len().alias("n")).sort("level").iter_rows(named=True):
            print(f"    {r['level']}: {r['n']:6d}")

    out = pl.concat(frames, how="diagonal_relaxed")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT)
    print(f"\n已写出 {OUT} ({out.height} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

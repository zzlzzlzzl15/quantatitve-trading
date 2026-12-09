"""形态选股能力的决定性检验 —— 逐信号横截面对比。

## 检验的问题

"形态能不能选股" 这个问题, 最干净的检验不是组合回测 (组合回测会被
止损/止盈/持有期/仓位这些参数污染), 而是**逐信号横截面对比**:

> 同一天、同一批信号, 命中形态的那只股票, 比**同一天随机抽的**另一只股票,
> 未来 N 日的收益差多少?

这个对比天然控制了:
- 市场择时 (同一天)
- 成本与交易时点 (同一天进同一天出)
- 大盘 beta (同一天)
- 小盘暴露 (同一天)

只剩一个变量: **这只股票是因为形态被选中的**。

## 方法

对每个信号日:
1. 取当天所有命中形态的股票;
2. 抽 1 只**形态命中股** (随机);
3. 抽 1 只**同一天的随机股** (从当日有行情的股票里抽);
4. 计算两者未来 5/10/20 日的收益, 记差值。

差值序列的均值 / 标准误 → t 统计。
再按 (日期) 聚类算稳健 t (同一天的多笔不独立)。

如果形态有信息, 差值均值应显著为正。

## 输出

`reports/pattern_events/selection_power.parquet`
    horizon, n, 均值差, t, 聚类t, 逐年均值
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

DATA = ROOT / "external" / "tick-stock-panel" / "data" / "kline_daily_enriched"
SIGNALS = ROOT / "reports" / "pattern_events" / "stock_talib_signals.parquet"


def load_panel(start: str, end: str | None) -> pl.DataFrame:
    """全市场日K 面板 (symbol, date, close) —— 复权价, 用于算未来收益。"""
    import glob
    frames = []
    for path in sorted(glob.glob(str(DATA / "date=*" / "part.parquet"))):
        d = path.split("date=")[1].split("/")[0]
        if d < start:
            continue
        if end and d > end:
            break
        frames.append(pl.scan_parquet(path).select(
            ["symbol", "date", "close"]).collect())
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed").sort(["symbol", "date"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--n-days", type=int, default=3000,
                    help="抽样的信号日数 (按日分层随机)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kind", default="entry", choices=["entry", "standard"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    horizons = [int(x) for x in args.horizons.split(",")]

    sig = pl.read_parquet(SIGNALS).with_columns(pl.col("date").cast(pl.Date))
    sig = sig.filter(pl.col("kind") == args.kind)
    import datetime as _dt
    if args.end:
        sig = sig.filter(pl.col("date") <= _dt.date.fromisoformat(args.end))
    sig = sig.filter(pl.col("date") >= _dt.date.fromisoformat(args.start))
    print(f"信号 {sig.height} 条, {sig['date'].n_unique()} 个信号日", flush=True)

    panel = load_panel(args.start, args.end)
    print(f"行情面板 {panel.height} 行, {panel['symbol'].n_unique()} 只, "
          f"{time.time()-t0:.0f}s", flush=True)

    # 每只股票的未来 N 日收益 (后复权 close 的 N 日变化)
    for h in horizons:
        panel = panel.with_columns(
            (pl.col("close").shift(-h) / pl.col("close") - 1.0).alias(f"fwd{h}")
        )
    panel = panel.with_columns(pl.col("date").cast(pl.Utf8).alias("dstr"))
    fwd = {h: panel.select(["symbol", "date", f"fwd{h}"]) for h in horizons}

    # 信号日 → 当天的命中股票
    by_day: dict[object, list[str]] = {}
    for d, g in sig.group_by("date"):
        by_day[d[0] if isinstance(d, (list, tuple)) else d] = g["symbol"].to_list()
    all_days = sorted(by_day.keys())
    print(f"信号日 {len(all_days)} 个", flush=True)

    # 每日行情 → 当天有行情的股票集合 + 未来收益
    print("建立每日索引 ...", flush=True)
    day_map: dict[object, dict[str, dict]] = {}
    for row in panel.iter_rows(named=True):
        rec = {f"fwd{h}": row[f"fwd{h}"] for h in horizons}
        day_map.setdefault(row["date"], {})[row["symbol"]] = rec
    print(f"  每日索引 {len(day_map)} 天, {time.time()-t0:.0f}s", flush=True)

    # 抽样信号日
    if len(all_days) > args.n_days:
        pick = rng.choice(len(all_days), size=args.n_days, replace=False)
        sample_days = [all_days[i] for i in sorted(pick)]
    else:
        sample_days = all_days

    rows = []
    for d in sample_days:
        hit = by_day.get(d)
        if not hit or len(hit) < 2:
            continue
        bar = day_map.get(d)
        if not bar:
            continue
        universe = list(bar.keys())
        if len(universe) < 50:
            continue
        # 形态命中股 (随机取 1 只)
        hs = hit[rng.integers(0, len(hit))]
        hrec = bar.get(hs)
        if hrec is None or hrec[f"fwd{horizons[0]}"] is None:
            continue
        # 同日的随机股 (从**当日有行情**的股票里抽, 且不含命中股)
        for _ in range(20):
            rs = universe[rng.integers(0, len(universe))]
            if rs != hs:
                break
        rrec = bar.get(rs)
        if rrec is None or rrec[f"fwd{horizons[0]}"] is None:
            continue
        row = {"date": d, "hit_symbol": hs, "rand_symbol": rs}
        ok = True
        for h in horizons:
            hv, rv = hrec[f"fwd{h}"], rrec[f"fwd{h}"]
            if hv is None or rv is None:
                ok = False
                break
            row[f"hit{h}"] = hv
            row[f"rand{h}"] = rv
            row[f"diff{h}"] = hv - rv
        if ok:
            rows.append(row)

    df = pl.DataFrame(rows)
    print(f"\n配对样本 {df.height} 对 ({time.time()-t0:.0f}s)\n")

    out_rows = []
    for h in horizons:
        diff = df[f"diff{h}"].to_numpy().astype(float)
        diff = diff[np.isfinite(diff)]
        if diff.size == 0:
            continue
        t = diff.mean() / (diff.std(ddof=1) / math_sqrt(diff.size))
        # 按日期聚类的稳健 t (同一天可能有多对)
        g = df.select(["date", f"diff{h}"]).group_by("date").agg(
            pl.col(f"diff{h}").mean().alias("m"))
        dm = g["m"].to_numpy().astype(float)
        dm = dm[np.isfinite(dm)]
        t_clu = (dm.mean() / (dm.std(ddof=1) / math_sqrt(dm.size))
                 if dm.size > 2 and dm.std(ddof=1) > 0 else 0.0)
        # 逐年
        df2 = df.with_columns(pl.col("date").dt.year().alias("y"))
        yr = df2.group_by("y").agg(pl.col(f"diff{h}").mean().alias("m"))
        yr_mean = yr["m"].to_numpy().astype(float)
        out_rows.append({
            "horizon": h, "n": diff.size,
            "形态股平均收益": float(df[f"hit{h}"].mean()),
            "随机股平均收益": float(df[f"rand{h}"].mean()),
            "差值均值": float(diff.mean()),
            "差值t": float(t),
            "聚类t": float(t_clu),
            "胜率(形态>随机)": float((diff > 0).mean()),
            "逐年均值最大": float(yr_mean.max()),
            "逐年均值最小": float(yr_mean.min()),
            "逐年为正": int((yr_mean > 0).sum()),
            "逐年数": len(yr_mean),
        })

    res = pl.DataFrame(out_rows)
    print(res)
    print("\n判定 (Bonferroni: 3 个 horizon, |t| ≥ 2.39):")
    for r in out_rows:
        ok = abs(r["差值t"]) >= 2.39 and abs(r["聚类t"]) >= 2.39
        print(f"  {r['horizon']:>3} 日: 差值均值 {r['差值均值']:+.4%} "
              f"t={r['差值t']:+.2f} 聚类t={r['聚类t']:+.2f} "
              f"逐年为正 {r['逐年为正']}/{r['逐年数']} → "
              f"{'✅ 显著' if ok else '❌ 不显著'}")

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / "selection_power.parquet")
    res.write_parquet(out)
    df.write_parquet(str(out).replace(".parquet", "_pairs.parquet"))
    print(f"\n已保存 {out}")


def math_sqrt(x):
    return float(np.sqrt(x))


if __name__ == "__main__":
    main()

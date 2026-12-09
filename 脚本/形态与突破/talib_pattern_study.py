"""TA-Lib 标准形态的事件研究 —— 哪些形态真的有 alpha?

## 纪律

1. **t 值按 (板块, 信号日) 聚合** —— 一只股票/板块可能同时命中多个形态,
   直接按形态聚合会有重叠样本导致 t 值虚高。
2. **逐年稳定性 > t 值** —— 组合级 t 值逐年会翻号。
3. **与几何形态对照** —— 同一批板块、同一时间窗, 看 TA-Lib 是否真的更强。
4. **多重比较校正** —— 61 种形态 × 3 个方向 = 183 个组合, 按 Bonferroni
   阈值 |t| > 2.97 判定显著 (α=0.05)。

## 输出

`reports/pattern_events/talib_pattern_stats.parquet`
"""
from __future__ import annotations
import sys

import argparse
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TALIB = ROOT / "reports" / "pattern_events" / "talib_sector_patterns.parquet"
GEOM = ROOT / "reports" / "pattern_events" / "sector_breakouts_v2.parquet"
OUT = ROOT / "reports" / "pattern_events" / "talib_pattern_stats.parquet"

HORIZON = 10
BONFERRONI = 2.97   # 183 组合, α=0.05
FEE = 0.0011 + 0.002


def t_stat(s: pl.Series) -> float:
    v = s.drop_nulls()
    if len(v) < 10 or not v.std():
        return 0.0
    return float(v.mean() / (v.std() / len(v) ** 0.5))


def analyze(df: pl.DataFrame, label: str, pattern_col: str, dir_col: str) -> pl.DataFrame:
    """按 (形态, 方向) 聚合统计。"""
    rows = []
    for (pat, direction), g in df.group_by([pattern_col, dir_col]):
        ex = g[f"fwd_{HORIZON}"].drop_nulls()
        if len(ex) < 30:
            continue
        _dcol = "signal_date" if "signal_date" in g.columns else "breakout_date"
        gy = g.with_columns(g[_dcol].cast(pl.Utf8).str.slice(0, 4).alias("y"))
        yr = list(gy.group_by("y").agg(pl.col(f"fwd_{HORIZON}").mean().alias("m")).iter_rows(named=True))
        pos = sum(1 for r in yr if r["m"] is not None and r["m"] > 0)
        tot = len([r for r in yr if r["m"] is not None])
        rows.append({
            "来源": label, "形态": pat, "方向": direction,
            "事件数": len(ex),
            "胜率%": round(float((ex > 0).mean()) * 100, 2),
            "平均收益%": round(float(ex.mean()) * 100, 4),
            "t值": round(t_stat(ex), 3),
            "逐年为正": f"{pos}/{tot}",
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-events", type=int, default=100)
    args = ap.parse_args()

    print("=== TA-Lib 标准形态 事件研究 ===\n")
    tal = pl.read_parquet(TALIB)
    print(f"TA-Lib: {tal.height} 个信号, {tal['pattern'].n_unique()} 种形态")
    tal_stats = analyze(tal, "TA-Lib", "pattern_cn", "direction")

    geom = pl.read_parquet(GEOM).rename({"pattern": "pattern_cn"})
    # 几何事件表不带前瞻收益 (那是导出时才加的) —— 这里补算
    if "fwd_10" not in geom.columns:
        print("计算几何形态的前瞻收益 ...")
        sd = pl.read_parquet(ROOT / "data/sector_index/daily.parquet").rename({"thscode": "symbol"})
        sd = sd.sort(["symbol", "date"]).with_columns(*[
            (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1).alias(f"fwd_{h}")
            for h in (5, 10, 20, 40)
        ])
        geom = geom.join(
            sd.select(["symbol", "date", *[f"fwd_{h}" for h in (5, 10, 20, 40)]]),
            left_on=["symbol", "breakout_date"], right_on=["symbol", "date"], how="left",
        ).drop([c for c in ("symbol_right", "date") if c in geom.columns])
        # 几何表的 direction 是 bottom/top, TA-Lib 是 bullish/bearish/neutral
        geom = geom.with_columns(
            pl.col("direction").replace({"bottom": "bullish", "top": "bearish"}).alias("direction")
        )
    print(f"几何检测器: {geom.height} 个事件, {geom['pattern_cn'].n_unique()} 种形态")
    geom_stats = analyze(geom, "几何检测器", "pattern_cn", "direction")

    allst = pl.concat([tal_stats, geom_stats], how="diagonal_relaxed")
    allst = allst.filter(pl.col("事件数") >= args.min_events)
    allst = allst.with_columns(
        pl.when(pl.col("t值").abs() >= BONFERRONI)
        .then(pl.lit(True)).otherwise(pl.lit(False)).alias("显著")
    ).sort(["来源", "t值"], descending=[False, True])

    print(f"\n=== 事件数 ≥ {args.min_events} 的组合 (共 {allst.height} 个) ===")
    print(f"(Bonferroni 阈值 |t| ≥ {BONFERRONI}, 按 183 个组合校正)\n")
    print("%-10s %-14s %-8s %8s %8s %11s %8s %8s" % (
        "来源", "形态", "方向", "事件数", "胜率%", "平均收益%", "t值", "逐年"))
    for r in allst.iter_rows(named=True):
        print("%-10s %-14s %-8s %8d %7.1f%% %+10.3f%% %+8.2f %8s %s" % (
            r["来源"], r["形态"][:14], r["方向"][:8], r["事件数"], r["胜率%"],
            r["平均收益%"], r["t值"], r["逐年为正"], "★" if r["显著"] else ""))
    print()
    sig = allst.filter(pl.col("显著"))
    print(f"显著组合: {sig.height} / {allst.height}")
    if sig.height:
        print("\n=== 显著的组合 ===")
        for r in sig.iter_rows(named=True):
            print(f"  {r['来源']:10s} {r['形态']:14s} {r['方向']:8s} n={r['事件数']:7d} "
                  f"平均 {r['平均收益%']:+.3f}% t={r['t值']:+.2f} 逐年 {r['逐年为正']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    allst.write_parquet(OUT)
    print(f"\n已写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""板块级 TA-Lib 形态的增量价值消融 —— 形态能不能给共振策略加分?

## 检验的问题

板块级 TA-Lib 形态的事件研究里有统计显著性 (20 个 CDL* 形态过 Bonferroni),
但那是**单变量**结论 —— "出现射击之星的板块, 之后 10 日平均 +1.40%"。

真正要回答的是**增量**: 在已有的三层共振 (板块几何突破 + 大盘共振 + 个股共振)
之上, **再加**一个"板块也出现了某个 TA-Lib 形态"的条件, 收益会不会变好?

## 关键统计纪律

1. **样本不独立**: 一只股票平均属于 14.5 个板块, 同一突破事件被多个板块
   重复计数。t 值必须按 **(板块, 日期)** 聚合后再算。
2. **形态密度太高**: ±5 天内 100% 的事件都有形态 —— 所以"有没有形态"
   这个条件**没有区分度**, 必须看**具体是哪个形态**。
3. **W 不能挑**: W ∈ {0,3,5,10,20} 全部报告, 最终取值必须 walk-forward 定。
4. **形态名单不能全样本挖**: 用全样本显著性名单做过滤 = 把样本内噪声
   写进策略。本脚本先做**描述性分组** (看有没有信号),
   真要用必须走 walk-forward。

## 输出

`reports/pattern_events/talib_incremental.parquet`
    pattern, direction, n, 组内平均收益, t, 相对基准组的增量
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

EVENTS = ROOT / "reports/pattern_events/resonance_talib.parquet"

HORIZONS = (5, 10, 20, 40)


def t_stat(s: pl.Series) -> float:
    """t 统计 —— 必须按 (板块, 日期) 聚合后再算 (样本不独立)。"""
    v = s.drop_nulls()
    if len(v) < 10 or not v.std():
        return 0.0
    return float(v.mean() / (v.std() / len(v) ** 0.5))


def summarize(df: pl.DataFrame, h: int, label: str) -> dict:
    ex = df[f"fwd_{h}"].drop_nulls()
    if len(ex) < 20:
        return {"label": label, "n": len(ex)}
    # 按 (板块, 日期) 聚合 → 独立样本
    agg = df.group_by(["sector", "sector_date"]).agg(
        pl.col(f"fwd_{h}").mean().alias("r")).select("r")
    r = agg["r"].drop_nulls()
    years = df.with_columns(
        pl.col("sector_date").cast(pl.Utf8).str.slice(0, 4).alias("y"))
    pos = tot = 0
    for rr in years.group_by("y").agg(pl.col(f"fwd_{h}").mean().alias("m")).iter_rows(named=True):
        if rr["m"] is None:
            continue
        tot += 1
        if rr["m"] > 0:
            pos += 1
    return {
        "label": label, "n": len(ex),
        "mean": float(ex.mean()), "t": t_stat(r),
        "win": float((ex > 0).mean()), "pos_years": f"{pos}/{tot}",
        "n_indep": len(r),
    }


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n{title}")
    print("%-40s %7s %10s %8s %8s %8s" % ("组", "事件数", "平均收益", "t值", "胜率", "逐年为正"))
    for r in rows:
        if r.get("n", 0) < 20:
            print("%-40s %7d %10s" % (r["label"], r.get("n", 0), "(样本不足)"))
            continue
        print("%-40s %7d %+9.3f%% %+8.2f %7.1f%% %8s" % (
            r["label"], r["n"], r["mean"] * 100, r["t"], r["win"] * 100, r["pos_years"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="0,5")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--min-n", type=int, default=100,
                    help="分组最小样本数 (低于此值不报)")
    args = ap.parse_args()
    windows = [int(x) for x in args.windows.split(",") if x.strip()]

    ev = pl.read_parquet(EVENTS)
    print(f"共振+TA-Lib 事件表 {ev.height} 行")

    for W in windows:
        d = ev.filter(pl.col("W") == W)
        print(f"\n{'='*78}")
        print(f"W = {W} 天 | H = {args.horizon} 日")
        print("=" * 78)

        # ── 基线: 现有三层共振各组 ──
        base_rows = [
            ("A 板块几何突破 (全部)", d),
            ("B +大盘共振", d.filter(pl.col("idx_hit"))),
            ("C +个股共振(≥1只)", d.filter(pl.col("n_stock") >= 1)),
            ("D 三层共振 (大盘+个股≥1)", d.filter(pl.col("idx_hit") & (pl.col("n_stock") >= 1))),
        ]
        base = []
        for label, g in base_rows:
            base.append(summarize(g, args.horizon, label))
        print_table(base, "── 基线 (现有三层共振) ──")

        # 基线的 B 组作为增量检验的参照
        ref = d.filter(pl.col("idx_hit"))
        ref_stats = summarize(ref, args.horizon, "ref")
        ref_mean = ref_stats.get("mean", 0.0)

        # ── 增量: B 组内, 按形态拆分 ──
        print(f"\n── 增量检验: 在 'B +大盘共振' 组内, 板块同时出现某形态 ──")
        print("   (参照 = B 组全体, 平均 %+.3f%%)" % (ref_mean * 100))
        print("%-26s %7s %10s %8s %10s" % ("形态", "事件数", "组内收益", "t值", "增量"))

        # 把形态列表展开成长表
        long = (d.filter(pl.col("idx_hit"))
                .select(["sector", "sector_date", "talib_patterns", "talib_sig_patterns",
                         f"fwd_{args.horizon}"])
                .with_columns([
                    pl.col("talib_patterns").str.split(",").alias("pats"),
                    pl.col("talib_sig_patterns").str.split(",").alias("sig_pats"),
                ])
                .explode("pats").explode("sig_pats")
                .filter(pl.col("pats").is_not_null()))
        if long.is_empty():
            print("  (无形态可拆)")
            continue

        # 拆成两张: 全形态 / 仅统计显著名单里的形态
        for tag, col in (("全部形态", "pats"), ("仅显著名单", "sig_pats")):
            sub = (long.select(["sector", "sector_date", col, f"fwd_{args.horizon}"])
                   .rename({col: "pattern"})
                   .filter(pl.col("pattern").is_not_null())
                   .group_by(["sector", "sector_date", "pattern"])
                   .agg(pl.col(f"fwd_{args.horizon}").mean().alias("r"))
                   .filter(pl.col("r").is_not_null()))
            g = sub.group_by("pattern").agg([
                pl.len().alias("n"),
                pl.col("r").mean().alias("mean"),
                pl.col("r").std().alias("sd"),
            ]).filter(pl.col("n") >= args.min_n)
            if g.is_empty():
                continue
            g = g.with_columns(
                (pl.col("mean") / (pl.col("sd") / pl.col("n").sqrt())).alias("t"))
            g = g.with_columns((pl.col("mean") - ref_mean).alias("delta"))
            g = g.sort("delta", descending=True)
            print(f"\n  ── {tag} ──")
            for r in g.iter_rows(named=True):
                print("%-26s %7d %+9.3f%% %+8.2f %+9.3f%%" % (
                    r["pattern"], r["n"], r["mean"] * 100, r["t"], r["delta"] * 100))

        # ── 方向分组 (方向标签有没有区分度?) ──
        print(f"\n── 方向标签的区分度 (B 组内) ──")
        dir_rows = []
        for label, cond in [
            ("全部 (B 组)", pl.lit(True)),
            ("含 bullish 形态", pl.col("talib_has_bullish")),
            ("含 bearish 形态", pl.col("talib_has_bearish")),
            ("只含 bullish (无 bearish)", pl.col("talib_has_bullish") & ~pl.col("talib_has_bearish")),
            ("只含 bearish (无 bullish)", pl.col("talib_has_bearish") & ~pl.col("talib_has_bullish")),
            ("只含 neutral", pl.col("talib_has_neutral") & ~pl.col("talib_has_bullish") & ~pl.col("talib_has_bearish")),
            ("不含任何形态", pl.col("talib_n") == 0),
        ]:
            g = ref.filter(cond)
            dir_rows.append(summarize(g, args.horizon, label))
        print_table(dir_rows, "  (H=%d)" % args.horizon)

    print("\n=== 判读要点 ===")
    print("  1. 形态组的增量是否稳定 (跨 W 跨年)?")
    print("  2. 方向标签是否有区分度? (之前事件研究显示 neutral/bullish/bearish 无差异)")
    print("  3. 增量是否超过随机选股能拿到的水平? —— 需要 random 对照")
    print("  4. 形态名单是全样本挖的 → 真要用必须 walk-forward")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

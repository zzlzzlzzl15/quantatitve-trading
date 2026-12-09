"""板块级 TA-Lib 形态的 walk-forward 验证 —— 形态名单能不能扛住样本外?

## 为什么必须做这个

消融 (`resonance_talib_ablation.py`) 里每个形态的"增量"看起来都很漂亮:
    W=0: short_line_candle +3.83% (t=+14.69), marubozu +2.99% (t=+12.63)
    W=5: morning_star    +3.64% (t=+8.28),  advance_block +3.44% (t=+19.23)

但**赢家在 W=0 和 W=5 之间完全换人**, 方向标签的优劣也翻转
(W=0 看涨形态更好, W=5 看跌形态更好)。这是噪声的典型特征。

所以必须做 walk-forward:
    每一年只允许用**该年之前**的数据挑形态 → 在**测试年**评估。
    如果形态名单有真信息, 测试年的增量应该还在。

## 同时做随机对照

形态名单是全样本挖的, 所以即使 walk-forward 通过, 也要问:
    "随便挑同样数量的形态" 能拿到同样的增量吗?
    → 用随机形态名单做对照, 跑 N 个种子。

## 判定标准 (事先声明)

形态名单被认为"有信息", 必须同时满足:
    A. walk-forward 测试年增量的 t ≥ 2 (且方向为正)
    B. 逐年增量为正 ≥ 60%
    C. 显著优于随机形态名单 (分位 ≥ 95%)

## 输出

`reports/pattern_events/talib_walkforward.parquet`
    year, n_patterns_selected, test_mean, test_delta, test_t, per_year_pos
`reports/pattern_events/talib_walkforward_random.parquet`
    seed, test_delta, ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

EVENTS = ROOT / "reports" / "pattern_events/resonance_talib.parquet"
HORIZON = 10


def explode_patterns(d: pl.DataFrame, h: int) -> pl.DataFrame:
    """把形态列表炸开成 (sector, date, pattern, ret) 长表, 并按事件去重。"""
    long = (d.select(["sector", "sector_date", "talib_patterns", f"fwd_{h}"])
            .with_columns(pl.col("talib_patterns").str.split(",").alias("pats"))
            .explode("pats")
            .filter(pl.col("pats").is_not_null() & (pl.col("pats") != ""))
            .rename({"pats": "pattern"})
            .group_by(["sector", "sector_date", "pattern"])
            .agg(pl.col(f"fwd_{h}").mean().alias("r"))
            .filter(pl.col("r").is_not_null()))
    return long


def group_stats(long: pl.DataFrame) -> pl.DataFrame:
    """每个形态在 (板块, 日期) 聚合后的统计。"""
    if long.is_empty():
        return pl.DataFrame()
    g = long.group_by("pattern").agg([
        pl.len().alias("n"),
        pl.col("r").mean().alias("mean"),
        pl.col("r").std().alias("sd"),
    ])
    return g.with_columns(
        (pl.col("mean") / (pl.col("sd") / pl.col("n").sqrt())).alias("t")
    ).filter(pl.col("n") >= 50)


def eval_selection(d: pl.DataFrame, long: pl.DataFrame,
                   selected: set[str], h: int, ref_mean: float) -> dict:
    """在 d 上应用"形态名单"筛选, 返回增量统计。"""
    if not selected or long.is_empty():
        return {"n": 0, "mean": None, "delta": None, "t": 0.0}
    sel = long.filter(pl.col("pattern").is_in(list(selected)))
    if sel.is_empty():
        return {"n": 0, "mean": None, "delta": None, "t": 0.0}
    # 命中名单的事件 = 该 (板块, 日期) 上出现了名单内的任一形态
    hit_keys = sel.select(["sector", "sector_date"]).unique()
    sub = d.join(hit_keys, on=["sector", "sector_date"], how="semi")
    r = sub[f"fwd_{h}"].drop_nulls()
    if len(r) < 20:
        return {"n": len(r), "mean": None, "delta": None, "t": 0.0}
    t = float(r.mean() / (r.std() / len(r) ** 0.5)) if r.std() else 0.0
    return {"n": len(r), "mean": float(r.mean()),
            "delta": float(r.mean()) - ref_mean, "t": t}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="0,5")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--top-k", type=int, default=5,
                    help="每种选法里挑几个形态")
    ap.add_argument("--min-train-years", type=int, default=2,
                    help="训练段至少几年 (不足就不做 walk-forward)")
    ap.add_argument("--n-random", type=int, default=200,
                    help="随机形态名单对照的次数")
    ap.add_argument("--seed", type=int, default=20240101)
    args = ap.parse_args()
    windows = [int(x) for x in args.windows.split(",") if x.strip()]
    h = args.horizon

    ev = pl.read_parquet(EVENTS)
    rng = np.random.default_rng(args.seed)

    all_rows = []
    all_rand = []

    for W in windows:
        d = ev.filter(pl.col("W") == W)
        if d.is_empty():
            continue
        d = d.with_columns(pl.col("sector_date").dt.year().alias("y"))
        long = explode_patterns(d, h)
        years = sorted(d["y"].unique().to_list())
        if not years:
            continue
        print(f"\n{'='*78}")
        print(f"W={W} | H={h} | 年份 {years[0]}~{years[-1]}")
        print("=" * 78)

        for k in range(args.min_train_years, len(years)):
            tr_years = years[:k]
            te_year = years[k]
            tr = d.filter(pl.col("y").is_in(tr_years))
            te = d.filter(pl.col("y") == te_year)

            # ── 训练段: 选形态 ──
            tr_long = explode_patterns(tr, h)
            stats = group_stats(tr_long)
            if stats.is_empty():
                continue
            # 参照 = 训练段 "大盘共振" 组的平均收益
            tr_ref = tr.filter(pl.col("idx_hit"))[f"fwd_{h}"].drop_nulls()
            ref_mean = float(tr_ref.mean()) if len(tr_ref) else 0.0

            # 选法 1: 训练段 t 最高的 top-k
            top_t = set(stats.sort("t", descending=True).head(args.top_k)["pattern"].to_list())
            # 选法 2: 训练段"增量"最高的 top-k
            tr_hit = (tr_long.filter(pl.col("pattern").is_in(list(top_t)))
                      .select(["sector", "sector_date"]).unique())
            tr_sub = tr.join(tr_hit, on=["sector", "sector_date"], how="semi")
            tr_hit_mean = float(tr_sub[f"fwd_{h}"].drop_nulls().mean())
            deltas = stats.with_columns((pl.col("mean") - ref_mean).alias("delta"))
            top_d = set(deltas.sort("delta", descending=True).head(args.top_k)["pattern"].to_list())

            # ── 测试段评估 ──
            te_long = explode_patterns(te, h)
            te_ref = te.filter(pl.col("idx_hit"))[f"fwd_{h}"].drop_nulls()
            te_ref_mean = float(te_ref.mean()) if len(te_ref) else 0.0

            row = {"W": W, "测试年": te_year, "训练段": f"{tr_years[0]}-{tr_years[-1]}",
                   "测试参照": te_ref_mean}
            for name, sel in (("t_top", top_t), ("delta_top", top_d)):
                r = eval_selection(te, te_long, sel, h, te_ref_mean)
                row[f"{name}_名单"] = ",".join(sorted(sel))
                row[f"{name}_n"] = r["n"]
                row[f"{name}_收益"] = r["mean"]
                row[f"{name}_增量"] = r["delta"]
                row[f"{name}_t"] = r["t"]
            all_rows.append(row)
            print(f"  {tr_years[0]}-{tr_years[-1]} → {te_year}: "
                  f"t_top 增量 {row['t_top_增量']:+.3%} (t={row['t_top_t']:+.2f}, n={row['t_top_n']}) | "
                  f"delta_top 增量 {row['delta_top_增量']:+.3%} (t={row['delta_top_t']:+.2f}, n={row['delta_top_n']})"
                  if row["t_top_增量"] is not None else
                  f"  {tr_years[0]}-{tr_years[-1]} → {te_year}: 样本不足")

        # ── 随机形态名单对照 ──
        # 用**全部**形态做随机抽样, 看随机名单能达到的增量分布
        print(f"\n  ── 随机形态名单对照 (n={args.n_random}) ──")
        all_pats = sorted(explode_patterns(d, h)["pattern"].unique().to_list())
        stats_all = group_stats(explode_patterns(d, h))
        for name in ("t_top", "delta_top"):
            deltas = []
            for i in range(args.n_random):
                if len(all_pats) < args.top_k:
                    break
                sel = set(rng.choice(all_pats, size=args.top_k, replace=False).tolist())
                r = eval_selection(d, explode_patterns(d, h), sel, h, 0.0)
                if r["delta"] is not None:
                    deltas.append(r["delta"])
            if not deltas:
                continue
            arr = np.array(deltas)
            wf = [x for x in all_rows if x["W"] == W and f"{name}_增量" in x
                  and x[f"{name}_增量"] is not None]
            wf_vals = np.array([x[f"{name}_增量"] for x in wf]) if wf else np.array([])
            print(f"    {name}: 随机名单增量 中位 {np.median(arr):+.3%} "
                  f"95分位 {np.percentile(arr,95):+.3%} | "
                  f"walk-forward 各年增量 {len(wf_vals)} 个")
            for x in wf:
                pct = float((arr < x[f"{name}_增量"]).mean())
                x[f"{name}_随机分位"] = pct
                all_rand.append({"W": W, "选法": name, "测试年": x["测试年"],
                                 "增量": x[f"{name}_增量"], "随机分位": pct})
            if len(wf_vals):
                pcts = []
                for x in wf:
                    p = x.get(name + "_随机分位")
                    pcts.append("n/a" if p is None else f"{p:.0%}")
                print(f"      walk-forward 增量的随机分位: {pcts}")

    if all_rows:
        res = pl.DataFrame(all_rows)
        out = ROOT / "reports/pattern_events/talib_walkforward.parquet"
        res.write_parquet(out)
        print(f"\n=== walk-forward 汇总 ===")
        cols = [c for c in ("W", "测试年", "训练段", "t_top_增量", "t_top_t",
                            "delta_top_增量", "delta_top_t", "t_top_随机分位",
                            "delta_top_随机分位") if c in res.columns]
        print(res.select(cols))
        for name in ("t_top", "delta_top"):
            v = [x for x in all_rows if x.get(f"{name}_增量") is not None]
            if v:
                pos = sum(1 for x in v if x[f"{name}_增量"] > 0)
                ts = [x[f"{name}_t"] for x in v]
                print(f"\n{name}: 测试年增量为正 {pos}/{len(v)} | "
                      f"平均 t {np.mean(ts):+.2f} | "
                      f"显著(|t|>=2)的年份 {sum(1 for t in ts if abs(t)>=2)}/{len(v)}")
        print(f"\n已保存 {out}")
    if all_rand:
        pl.DataFrame(all_rand).write_parquet(
            ROOT / "reports/pattern_events/talib_walkforward_random.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

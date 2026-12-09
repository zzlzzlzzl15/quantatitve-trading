"""W=0 稳定核心形态的最终验证 —— walk-forward + 成本 + 稳健性。

## 为什么只测 W=0

`resonance_talib_effect_size.py` 显示:
    W=0: 核心名单保留 60~68% 的事件, 增量 +0.67~+0.74% (H=5/10/20),
          扣双边成本后仍为正
    W=5: 核心名单保留 **99.7%** 的事件 —— 等于没筛, 增量 ≈ 0.000%

所以 W=5 不可用 (形态密度太高, 没有区分度)。**只有 W=0 有实际意义。**

## 本脚本要回答

"稳定核心"这个名单是**用全样本**算出来的 (含测试年) —— 所以必须重做成
真正的 walk-forward: 每一年的名单只用该年**之前**的数据算。

检验:
    A. walk-forward 名单在测试年的增量 (是否还在)
    B. 扣掉双边成本后是否还为正
    C. 保留比例 (筛掉太多就没意义了)
    D. 去掉最好的一年后是否还成立 (稳健性)
    E. 与随机名单的逐年对比

## 输出

`reports/pattern_events/talib_final_wf.parquet`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

EVENTS = ROOT / "reports/pattern_events/resonance_talib.parquet"
FEE = 0.0011 + 0.002      # 板块交易往返成本


def explode(d: pl.DataFrame, h: int) -> pl.DataFrame:
    return (d.select(["sector", "sector_date", "talib_patterns", f"fwd_{h}"])
            .with_columns(pl.col("talib_patterns").str.split(",").alias("pats"))
            .explode("pats")
            .filter(pl.col("pats").is_not_null() & (pl.col("pats") != ""))
            .rename({"pats": "pattern"})
            .group_by(["sector", "sector_date", "pattern"])
            .agg(pl.col(f"fwd_{h}").mean().alias("r"))
            .filter(pl.col("r").is_not_null()))


def top_patterns(d: pl.DataFrame, h: int, top_n: int = 10,
                 min_n: int = 50) -> set[str]:
    """给定数据段, 按 t 值挑 top_n 个形态。"""
    long = explode(d, h)
    if long.is_empty():
        return set()
    g = long.group_by("pattern").agg([
        pl.len().alias("n"), pl.col("r").mean().alias("mean"),
        pl.col("r").std().alias("sd")]).filter(pl.col("n") >= min_n)
    if g.is_empty():
        return set()
    g = g.with_columns((pl.col("mean") / (pl.col("sd") / pl.col("n").sqrt())).alias("t"))
    return set(g.sort("t", descending=True).head(top_n)["pattern"].to_list())


def stable_core(d: pl.DataFrame, h: int, min_years: int = 2,
                top_n: int = 10) -> set[str]:
    """在给定数据段内, 挑"出现在 ≥半数年份 top-10"的形态 (稳定性筛选)。"""
    years = sorted(d["sector_date"].dt.year().unique().to_list())
    tops = []
    for y in years:
        dy = d.filter(pl.col("sector_date").dt.year() == y)
        s = top_patterns(dy, h, top_n)
        if s:
            tops.append(s)
    if not tops:
        return set()
    cnt: dict[str, int] = {}
    for s in tops:
        for p in s:
            cnt[p] = cnt.get(p, 0) + 1
    need = max(min_years, len(tops) // 2)
    return {p for p, c in cnt.items() if c >= need}


def eval_list(d: pl.DataFrame, long: pl.DataFrame, sel: set[str], h: int) -> dict:
    """在 d 上应用名单, 返回 (筛选后统计, 基线统计)。"""
    base = d.filter(pl.col("idx_hit"))
    if not sel or long.is_empty():
        return {"n": 0, "mean": None, "delta": None, "t": 0.0, "keep": 0.0,
                "base_mean": None}
    hit = long.filter(pl.col("pattern").is_in(list(sel))).select(
        ["sector", "sector_date"]).unique()
    sub = d.join(hit, on=["sector", "sector_date"], how="semi").filter(pl.col("idx_hit"))
    r = sub[f"fwd_{h}"].drop_nulls()
    br = base[f"fwd_{h}"].drop_nulls()
    if len(r) < 20 or len(br) < 20:
        return {"n": len(r), "mean": None, "delta": None, "t": 0.0,
                "keep": 0.0, "base_mean": float(br.mean()) if len(br) else None}
    m = float(r.mean())
    bm = float(br.mean())
    t = float(r.mean() / (r.std() / len(r) ** 0.5)) if r.std() else 0.0
    return {"n": len(r), "mean": m, "delta": m - bm, "t": t,
            "keep": sub.height / max(base.height, 1), "base_mean": bm}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=0, help="只测 W=0 (唯一有区分度的)")
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20240101)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    ev = pl.read_parquet(EVENTS)
    d = ev.filter(pl.col("W") == args.window)
    d = d.with_columns(pl.col("sector_date").dt.year().alias("y"))
    years = sorted(d["y"].unique().to_list())
    print(f"W={args.window} | 年份 {years[0]}~{years[-1]} | "
          f"事件 {d.height}")

    rows = []
    for h in [int(x) for x in args.horizons.split(",")]:
        print(f"\n{'='*80}")
        print(f"H = {h} 日")
        print("=" * 80)
        print("%-9s %-9s %7s %8s %10s %10s %8s %8s %9s" % (
            "训练段", "测试年", "名单数", "保留", "基线", "筛选后", "增量",
            "扣成本", "随机分位"))

        for k in range(2, len(years)):
            tr = d.filter(pl.col("y").is_in(years[:k]))
            te = d.filter(pl.col("y") == years[k])

            # ── 训练段: 算稳定核心名单 (只用训练数据) ──
            core = stable_core(tr, h)
            if not core:
                continue
            tr_long = explode(tr, h)
            te_long = explode(te, h)

            r = eval_list(te, te_long, core, h)
            if r["mean"] is None:
                print(f"{years[0]}-{years[k-1]:<6} {years[k]}  样本不足")
                continue

            # 随机对照
            all_pats = sorted(explode(d, h)["pattern"].unique().to_list())
            rand = []
            if len(all_pats) >= len(core):
                for _ in range(args.n_random):
                    sel = set(rng.choice(all_pats, size=len(core), replace=False).tolist())
                    rr = eval_list(te, te_long, sel, h)
                    if rr["delta"] is not None:
                        rand.append(rr["delta"])
            pct = float((np.array(rand) < r["delta"]).mean()) if rand else None

            rows.append({
                "H": h, "训练段": f"{years[0]}-{years[k-1]}", "测试年": years[k],
                "名单数": len(core), "名单": ",".join(sorted(core)),
                "保留": r["keep"], "基线": r["base_mean"], "筛选后": r["mean"],
                "增量": r["delta"], "扣成本": r["delta"] - 2 * FEE,
                "t": r["t"], "随机分位": pct,
                "随机中位增量": float(np.median(rand)) if rand else None,
            })
            row = rows[-1]
            print(f"{row['训练段']:<9} {years[k]:<9} {len(core):>7} "
                  f"{r['keep']:>7.1%} {r['base_mean']:>+9.3%} {r['mean']:>+9.3%} "
                  f"{r['delta']:>+8.3%} {r['delta']-2*FEE:>+8.3%} "
                  f"{r['t']:>+7.2f} "
                  f"{(f'{pct:.0%}' if pct is not None else '—')}")

    if not rows:
        print("无有效结果")
        return 1
    res = pl.DataFrame(rows)

    print(f"\n=== 汇总 (W={args.window}) ===")
    for h in sorted(res["H"].unique().to_list()):
        sub = res.filter(pl.col("H") == h)
        v = sub["增量"]
        vc = sub["扣成本"]
        pos = int((v > 0).sum())
        posc = int((vc > 0).sum())
        # 符号检验 (逐年增量 vs 随机中位)
        diffs = [x - y for x, y in zip(sub["增量"].to_list(),
                                       sub["随机中位增量"].to_list())
                 if y is not None]
        allpos = all(x > 0 for x in diffs) if diffs else False
        t = (np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
             if len(diffs) > 2 and np.std(diffs, ddof=1) > 0 else 0.0)
        print(f"  H={h:>2}: 增量为正 {pos}/{len(sub)} | 均值 {v.mean():+.3%} | "
              f"扣成本后为正 {posc}/{len(sub)} (均值 {vc.mean():+.3%})")
        print(f"        相对随机中位: 均值 {np.mean(diffs):+.3%} t={t:+.2f} "
              f"| 逐年全为正: {allpos} (符号检验 p={0.5**len(diffs):.3f})")
        # 去掉最好的一年
        if len(sub) > 1:
            best = sub.sort("增量", descending=True).head(1)
            rest = sub.filter(pl.col("增量") != best["增量"][0])
            print(f"        去掉增量最好的一年后: 均值 {rest['增量'].mean():+.3%} "
                  f"| 为正 {int((rest['增量']>0).sum())}/{rest.height}")

    out = ROOT / "reports/pattern_events/talib_final_wf.parquet"
    res.write_parquet(out)
    print(f"\n已保存 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

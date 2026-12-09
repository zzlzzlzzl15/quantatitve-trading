"""稳定核心形态的实际效果评估 —— 增量够不够撑起一个交易?

## 背景

`resonance_talib_stability.py` 的结论:
    稳定核心形态名单 (14~15 个) 相对随机形态名单, **5/5 年都为正**
    (W=0: +0.271% t=+2.16, 符号检验 p=0.031)
    但基线本身逐年波动 ±3% —— 增量的**绝对幅度很小**。

所以要问的不是"有没有统计显著性", 而是:
    **这个增量够不够撑起一个可交易策略?**

## 三个层次的检验

1. **净收益**: 形态筛选后的组合, 扣掉交易成本后还剩多少?
2. **换手**: 形态名单会筛掉多少事件? 换手成本会不会吃掉增量?
3. **稳健性**: 增量在不同 H (5/10/20/40)、不同 W、去掉最好的一年后还在吗?

## 输出

`reports/pattern_events/talib_effect_size.parquet`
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

# 板块交易的往返成本 (与项目其它脚本一致: 佣金+印花税+滑点)
FEE = 0.0011 + 0.002


def explode(d: pl.DataFrame, h: int) -> pl.DataFrame:
    return (d.select(["sector", "sector_date", "talib_patterns", f"fwd_{h}"])
            .with_columns(pl.col("talib_patterns").str.split(",").alias("pats"))
            .explode("pats")
            .filter(pl.col("pats").is_not_null() & (pl.col("pats") != ""))
            .rename({"pats": "pattern"})
            .group_by(["sector", "sector_date", "pattern"])
            .agg(pl.col(f"fwd_{h}").mean().alias("r"))
            .filter(pl.col("r").is_not_null()))


def stable_core(d: pl.DataFrame, h: int, min_years: int = 2,
                top_n: int = 10) -> set[str]:
    """稳定核心 = 出现在 ≥min_years 个年份的 top-10 里的形态。"""
    years = sorted(d["sector_date"].dt.year().unique().to_list())
    tops: list[set[str]] = []
    for y in years:
        dy = d.filter(pl.col("sector_date").dt.year() == y)
        ly = explode(dy, h)
        if ly.is_empty():
            continue
        g = ly.group_by("pattern").agg([
            pl.len().alias("n"), pl.col("r").mean().alias("mean"),
            pl.col("r").std().alias("sd")]).filter(pl.col("n") >= 50)
        if g.is_empty():
            continue
        g = g.with_columns((pl.col("mean") / (pl.col("sd") / pl.col("n").sqrt())).alias("t"))
        tops.append(set(g.sort("t", descending=True).head(top_n)["pattern"].to_list()))
    if not tops:
        return set()
    cnt: dict[str, int] = {}
    for s in tops:
        for p in s:
            cnt[p] = cnt.get(p, 0) + 1
    need = max(min_years, len(tops) // 2)
    return {p for p, c in cnt.items() if c >= need}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="0,3,5,10,20")
    ap.add_argument("--horizons", default="5,10,20,40")
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/talib_effect_size.parquet"))
    args = ap.parse_args()

    ev = pl.read_parquet(EVENTS)
    rows = []

    for W in [int(x) for x in args.windows.split(",")]:
        d = ev.filter(pl.col("W") == W)
        if d.is_empty():
            continue
        for h in [int(x) for x in args.horizons.split(",")]:
            core = stable_core(d, h)
            if not core:
                continue
            long = explode(d, h)
            hit = long.filter(pl.col("pattern").is_in(list(core))).select(
                ["sector", "sector_date"]).unique()
            sel = d.join(hit, on=["sector", "sector_date"], how="semi")
            base = d.filter(pl.col("idx_hit"))
            sel_b = sel.filter(pl.col("idx_hit"))
            base_b = base

            keep_rate = sel.height / max(d.height, 1)
            if sel_b.is_empty() or base_b.is_empty():
                continue

            bm = float(base_b[f"fwd_{h}"].drop_nulls().mean())
            sm = float(sel_b[f"fwd_{h}"].drop_nulls().mean())
            rows.append({
                "W": W, "H": h, "n_core": len(core),
                "基线_n": base_b.height, "筛选后_n": sel_b.height,
                "保留比例": keep_rate,
                "基线收益": bm, "筛选后收益": sm,
                "增量": sm - bm,
                "增量扣成本后": (sm - bm) - 2 * FEE,
                "筛选后绝对收益": sm - 2 * FEE,
            })
            print(f"W={W:>2} H={h:>2} 核心 {len(core):>2} 个 | "
                  f"保留 {keep_rate:>5.1%} | 基线 {bm:+.3%} → 筛选后 {sm:+.3%} | "
                  f"增量 {sm-bm:+.3%} (扣双边成本后 {(sm-bm)-2*FEE:+.3%})")

    res = pl.DataFrame(rows)
    if res.is_empty():
        print("无有效结果")
        return 1

    print(f"\n=== 汇总 ===")
    print(f"增量中位数: {res['增量'].median():+.3%} | "
          f"扣成本后中位数: {res['增量扣成本后'].median():+.3%}")
    pos = int((res["增量"] > 0).sum())
    print(f"增量为正: {pos}/{res.height}")
    pos2 = int((res["增量扣成本后"] > 0).sum())
    print(f"扣成本后仍为正: {pos2}/{res.height}")
    print(f"保留比例中位数: {res['保留比例'].median():.1%}")

    # ── 去掉最好的一年 (稳健性) ──
    print(f"\n=== 稳健性: 去掉增量最好的一年后 ===")
    for W in sorted(res["W"].unique().to_list()):
        sub = res.filter(pl.col("W") == W)
        if sub.height < 2:
            continue
        worst = sub.sort("增量", descending=True).head(1)
        rest = sub.filter(pl.col("增量") != worst["增量"][0])
        print(f"  W={W}: 去掉最好的一行后 中位增量 {rest['增量'].median():+.3%} "
              f"(原本 {sub['增量'].median():+.3%}), 为正 {int((rest['增量']>0).sum())}/{rest.height}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(args.out)
    print(f"\n已保存 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

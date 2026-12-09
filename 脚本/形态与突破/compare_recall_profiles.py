"""召回层对照实验 —— 「宽松几何 + 精排」这套架构到底能不能成立?

## 问题

形态策略的通用架构是「**召回层放宽 + 精排层收紧**」:
用宽松的几何判据把候选形态尽量多捞出来, 再用打分/筛选挑出真正有效的。

本仓库的 v1 恰好是反过来的: 判据又严又少, 白名单在 (形态 × 级别) 上做精排。
于是有一个没人验证过的前提:

> **如果召回层放宽, 精排层能不能把噪声挑掉?**

本脚本直接检验这个前提。

## 设置

| | `strict` (v1 default 档) | `wide` (v2 召回层) |
|---|---|---|
| 几何判据 | 价差 ≤5%、反弹 ≥8%、颈线斜率 ≤1.2%、高度差 0.5~4×ATR | 价差 ≤8%、反弹 ≥5%、颈线斜率 ≤2.0%、高度差 0.3~6×ATR |
| 头肩底检测器 | 修正后 (肩/头接枢轴低点) | 修正后 |
| 事件数 | 33,570 | **63,887** (+90%) |

**唯一变量是几何判据的松紧**, 其余完全相同 (同一份行情、同样的突破确认、
同样的 H=10 标签、同样的等权基准)。

## 判据

- 若 `wide` 的白名单表现 ≥ `strict`, 说明「放宽召回 + 精排」可行;
- 若 `wide` 明显更差, 说明**精排层没能挑掉噪声** —— 在精排层被证伪的
  (LightGBM / 点时 kNN) 前提下, 放宽召回是**净损失**。

## 用法

    .venv/bin/python 脚本/形态与突破/compare_recall_profiles.py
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

from quantlab.patterns.validate_v2_patterns import (  # noqa: E402
    build_labeled, derive_whitelist, t_stat,
)

STRICT = ROOT / "reports" / "pattern_events" / "v2" / "sector_breakouts.parquet"
WIDE = ROOT / "reports" / "pattern_events" / "v2" / "sector_breakouts_wide.parquet"
HORIZONS = (5, 10, 20)


def profile_stats(df: pl.DataFrame, horizon: int = 10) -> dict:
    """某个事件集上的: 事件总数 / 逐组统计 / walk-forward 白名单表现。"""
    wl = derive_whitelist(df, horizon=horizon)
    rows = []
    for (direction, pattern, scale), sub in df.group_by(
            ["direction", "pattern", "scale"], maintain_order=True):
        m, t = t_stat(sub[f"ex_{horizon}"].to_numpy())
        rows.append({"direction": direction, "pattern": pattern, "scale": scale,
                     "n": sub.height, "ex": m, "t": t})
    stats = pl.DataFrame(rows)

    # 按 walk-forward 白名单切分事件
    df = df.with_columns(
        pl.concat_str([pl.col("pattern"), pl.lit("|"), pl.col("scale")]).alias("pkey"))
    df = df.with_columns(pl.col("breakout_date").dt.year().cast(pl.Utf8).alias("y"))

    def _kind(r) -> str:
        w = wl.get(r["y"], {})
        if r["pkey"] in w.get("buy", []):
            return "buy"
        if r["pkey"] in w.get("avoid", []):
            return "avoid"
        return "none"

    df = df.with_columns(
        pl.struct(["pkey", "y"]).map_elements(_kind, return_dtype=pl.Utf8).alias("kind"))
    out = {"n_events": df.height, "n_combos": stats.height, "whitelist": wl}
    for kind in ("buy", "avoid", "none"):
        sub = df.filter(pl.col("kind") == kind)
        if sub.height == 0:
            out[kind] = {"n": 0, "ex": 0.0, "t": 0.0, "years": []}
            continue
        m, t = t_stat(sub[f"ex_{horizon}"].to_numpy())
        years = []
        for year in sorted(set(sub["breakout_date"].dt.year().to_list())):
            ys = sub.filter(pl.col("breakout_date").dt.year() == year)
            my, ty = t_stat(ys[f"ex_{horizon}"].to_numpy())
            years.append((year, ys.height, my, ty))
        out[kind] = {"n": sub.height, "ex": m, "t": t, "years": years}
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", default=str(STRICT))
    ap.add_argument("--wide", default=str(WIDE))
    ap.add_argument("--horizon", type=int, default=10)
    args = ap.parse_args()

    results = {}
    tables = {}
    for name, path in (("strict", Path(args.strict)), ("wide", Path(args.wide))):
        if not path.exists():
            raise SystemExit(f"事件文件不存在: {path}")
        print(f"\n构建 {name} 标签 ... ({path.name})", flush=True)
        df = build_labeled(path, HORIZONS)
        res, stats = profile_stats(df, horizon=args.horizon)
        results[name] = res
        tables[name] = stats
        print(f"  事件 {res['n_events']} 条 / {res['n_combos']} 个组合")

    print("\n" + "=" * 88)
    print(f"召回层对照 (H={args.horizon}; 唯一变量 = 几何判据松紧)")
    print("=" * 88)
    print(f"{'事件集':<10}{'事件数':>9}{'组合数':>7}"
          f"{'买 n':>8}{'买 ex':>10}{'买 t':>8}"
          f"{'避 n':>8}{'避 ex':>10}{'避 t':>8}"
          f"{'其余 ex':>10}{'其余 t':>8}")
    print("-" * 106)
    for name in ("strict", "wide"):
        r = results[name]
        print(f"{name:<10}{r['n_events']:>9}{r['n_combos']:>7}"
              f"{r['buy']['n']:>8}{r['buy']['ex'] * 100:>9.2f}%{r['buy']['t']:>8.2f}"
              f"{r['avoid']['n']:>8}{r['avoid']['ex'] * 100:>9.2f}%{r['avoid']['t']:>8.2f}"
              f"{r['none']['ex'] * 100:>9.2f}%{r['none']['t']:>8.2f}")

    print("\n逐年:")
    for name in ("strict", "wide"):
        r = results[name]
        print(f"  [{name}]")
        for kind in ("buy", "avoid"):
            if not r[kind]["years"]:
                continue
            parts = [f"{y}:{ex * 100:+.2f}%(t{t:+.1f},n={n})"
                     for y, n, ex, t in r[kind]["years"]]
            print(f"    {kind:<6} {' '.join(parts)}")

    # 同一 (形态, 级别) 在两个事件集上的直接对照
    print("\n" + "=" * 88)
    print("同一 (方向 × 形态 × 级别) 在两个事件集上的 ex_10 对照")
    print("=" * 88)
    s = tables["strict"].rename({"n": "n_strict", "ex": "ex_strict", "t": "t_strict"})
    w = tables["wide"].rename({"n": "n_wide", "ex": "ex_wide", "t": "t_wide"})
    merged = s.join(w, on=["direction", "pattern", "scale"], how="inner")
    merged = merged.with_columns(
        (pl.col("ex_wide") - pl.col("ex_strict")).alias("delta"))
    print(f"{'方向':<7}{'形态':<24}{'级别':<7}"
          f"{'n严格':>8}{'ex严格':>10}{'t严格':>8}"
          f"{'n宽松':>8}{'ex宽松':>10}{'t宽松':>8}{'Δex':>10}")
    print("-" * 112)
    for r in merged.sort(["direction", "delta"]).iter_rows(named=True):
        print(f"{r['direction']:<7}{r['pattern']:<24}{r['scale']:<7}"
              f"{r['n_strict']:>8}{r['ex_strict'] * 100:>9.2f}%{r['t_strict']:>8.2f}"
              f"{r['n_wide']:>8}{r['ex_wide'] * 100:>9.2f}%{r['t_wide']:>8.2f}"
              f"{r['delta'] * 100:>9.2f}%")

    worse = merged.filter(pl.col("delta") < 0).height
    better = merged.filter(pl.col("delta") > 0).height
    print(f"\n放宽后变差的组合 {worse} 个, 变好的 {better} 个, "
          f"共 {merged.height} 个 —— "
          f"净效应 {'变差 (放宽召回是净损失)' if worse > better else '变好'}")

    out = ROOT / "reports" / "pattern_events" / "v2" / "recall_profile_comparison.parquet"
    merged.write_parquet(out)
    print(f"\n明细 → {out}")


if __name__ == "__main__":
    main()

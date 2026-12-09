"""板块级 TA-Lib 形态的**稳定性**分析 —— 形态名单能不能固定下来用?

## 背景

`resonance_talib_walkforward.py` 的结果:
    2024, 2025 → walk-forward 增量 +1.3% / +0.8~1.3% (t=+10~+23), 随机分位 94~98%
    2026        → walk-forward 增量 +0.26% / -1.0% (t=-11~-17), 随机分位 0~43%

2026 的失效有两种可能:
    (a) 形态名单本身没有稳定信息 (纯噪声)
    (b) 形态名单有效, 但 2026 的市场结构变了 (基线 B 组也从 +0.41% 掉到 -0.29%)

要区分 (a) 和 (b), 需要看**逐年都用同一份固定名单**的表现 ——
如果固定名单在 2024/2025 好、2026 差, 且**基线也同步变差**, 那是 (b);
如果固定名单在 2026 也好 (相对基线), 那才是 (a)。

## 三种名单来源

| 名单 | 构造 | 用途 |
|---|---|---|
| `full_sample` | 全样本 t 最高的 5 个 | 上界参照 (必然乐观) |
| `stable_core` | **逐年都进 top-10** 的形态 | 假设: 有真信息的形态会反复出现 |
| `walkforward` | 每年只用该年之前的数据选 | 现实可用的做法 |

再配 `random` 对照: 随机抽同样数量的形态, N 个种子。

## 输出

`reports/pattern_events/talib_stability.parquet`
    名单来源, 年份, n, 平均收益, 相对基线的增量, t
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

EVENTS = ROOT / "reports" / "pattern_events/resonance_talib.parquet"
HORIZON = 10


def explode(d: pl.DataFrame, h: int) -> pl.DataFrame:
    return (d.select(["sector", "sector_date", "talib_patterns", f"fwd_{h}"])
            .with_columns(pl.col("talib_patterns").str.split(",").alias("pats"))
            .explode("pats")
            .filter(pl.col("pats").is_not_null() & (pl.col("pats") != ""))
            .rename({"pats": "pattern"})
            .group_by(["sector", "sector_date", "pattern"])
            .agg(pl.col(f"fwd_{h}").mean().alias("r"))
            .filter(pl.col("r").is_not_null()))


def per_pattern_stats(long: pl.DataFrame) -> pl.DataFrame:
    g = long.group_by("pattern").agg([
        pl.len().alias("n"), pl.col("r").mean().alias("mean"),
        pl.col("r").std().alias("sd")])
    return g.with_columns(
        (pl.col("mean") / (pl.col("sd") / pl.col("n").sqrt())).alias("t")
    ).filter(pl.col("n") >= 50)


def apply_list(d: pl.DataFrame, long: pl.DataFrame, sel: set[str],
               h: int) -> pl.Series:
    """返回命中名单的事件的 fwd_h 序列。"""
    if not sel or long.is_empty():
        return pl.Series([], dtype=pl.Float64)
    hit = long.filter(pl.col("pattern").is_in(list(sel))).select(
        ["sector", "sector_date"]).unique()
    sub = d.join(hit, on=["sector", "sector_date"], how="semi")
    return sub[f"fwd_{h}"].drop_nulls()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="0,5")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20240101)
    args = ap.parse_args()
    h = args.horizon
    rng = np.random.default_rng(args.seed)

    ev = pl.read_parquet(EVENTS)
    ev = ev.with_columns(pl.col("sector_date").dt.year().alias("y"))

    rows = []
    for W in [int(x) for x in args.windows.split(",")]:
        d = ev.filter(pl.col("W") == W)
        long_all = explode(d, h)
        stats_all = per_pattern_stats(long_all)
        all_pats = sorted(stats_all["pattern"].to_list())

        # ── 名单 1: 全样本 t top-k ──
        full_list = set(stats_all.sort("t", descending=True)
                        .head(args.top_k)["pattern"].to_list())

        # ── 名单 2: 稳定核心 (逐年都进 top-10) ──
        # 用**逐年**的 top-10 名单求交集 —— 有真信息的形态会反复出现
        years = sorted(d["y"].unique().to_list())
        per_year_top: list[set[str]] = []
        for y in years:
            dy = d.filter(pl.col("y") == y)
            ly = explode(dy, h)
            sy = per_pattern_stats(ly)
            if sy.is_empty():
                continue
            per_year_top.append(set(sy.sort("t", descending=True)
                                    .head(10)["pattern"].to_list()))
        stable = set.intersection(*per_year_top) if per_year_top else set()
        # 交集太小时放宽到"出现在 ≥ 半数年份的 top-10"
        if len(stable) < args.top_k:
            cnt: dict[str, int] = {}
            for s in per_year_top:
                for p in s:
                    cnt[p] = cnt.get(p, 0) + 1
            need = max(2, len(per_year_top) // 2)
            stable = {p for p, c in cnt.items() if c >= need}

        # ── 逐年评估 ──
        print(f"\n{'='*86}")
        print(f"W={W} | H={h}")
        print(f"  全样本 t top-{args.top_k}: {sorted(full_list)}")
        print(f"  稳定核心 ({len(stable)} 个): {sorted(stable)}")
        print("=" * 86)
        print("%-14s %7s %10s %10s %8s %9s" % (
            "名单/组", "事件数", "平均收益", "相对基线", "t", "随机分位"))

        for y in years:
            dy = d.filter(pl.col("y") == y)
            ly = explode(dy, h)
            base = dy.filter(pl.col("idx_hit"))[f"fwd_{h}"].drop_nulls()
            if len(base) < 20:
                continue
            base_mean = float(base.mean())

            # 基线自身
            bt = float(base.mean() / (base.std() / len(base) ** 0.5)) if base.std() else 0.0
            rows.append({"W": W, "年份": y, "名单": "基线(B组)", "n": len(base),
                         "平均收益": base_mean, "相对基线": 0.0, "t": bt})
            print("%-14s %7d %+9.3f%% %10s %+8.2f %9s" % (
                "基线(B组)", len(base), base_mean * 100, "—", bt, "—"))

            for name, sel in (("全样本top", full_list), ("稳定核心", stable)):
                r = apply_list(dy, ly, sel, h)
                if len(r) < 20:
                    continue
                m = float(r.mean())
                t = float(r.mean() / (r.std() / len(r) ** 0.5)) if r.std() else 0.0
                rows.append({"W": W, "年份": y, "名单": name, "n": len(r),
                             "平均收益": m, "相对基线": m - base_mean, "t": t})
                print("%-14s %7d %+9.3f%% %+9.3f%% %+8.2f %9s" % (
                    name, len(r), m * 100, (m - base_mean) * 100, t, "—"))

            # 随机对照 (每个年份单独算分位)
            if len(all_pats) >= args.top_k:
                rand_deltas = []
                for _ in range(args.n_random):
                    sel = set(rng.choice(all_pats, size=args.top_k,
                                         replace=False).tolist())
                    r = apply_list(dy, ly, sel, h)
                    if len(r) >= 20:
                        rand_deltas.append(float(r.mean()) - base_mean)
                arr = np.array(rand_deltas)
                if arr.size:
                    med = float(np.median(arr))
                    p95 = float(np.percentile(arr, 95))
                    rows.append({"W": W, "年份": y, "名单": "随机(中位)",
                                 "n": 0, "平均收益": None,
                                 "相对基线": med, "t": None, "随机95分位": p95})
                    print("%-14s %7s %10s %+9.3f%% %8s %9s" % (
                        "随机(中位)", "—", "—", med * 100, "—",
                        f"95%={p95*100:+.2f}%"))
                    # 回填真实名单的随机分位
                    for rn in rows:
                        if (rn["W"] == W and rn["年份"] == y
                                and rn["名单"] in ("全样本top", "稳定核心")):
                            rn["随机分位"] = float((arr < rn["相对基线"]).mean())

    res = pl.DataFrame([r for r in rows if "相对基线" in r])
    out = ROOT / "reports/pattern_events/talib_stability.parquet"
    res.write_parquet(out)

    print(f"\n=== 汇总: 相对基线的增量 (逐年) ===")
    for name in ("全样本top", "稳定核心", "随机(中位)"):
        sub = res.filter(pl.col("名单") == name)
        if sub.is_empty():
            continue
        vals = sub["相对基线"].drop_nulls()
        print(f"  {name:<10} 逐年增量均值 {vals.mean():+.3%} | "
              f"为正年份 {int((vals>0).sum())}/{len(vals)} | "
              f"逐年值 {[f'{v:+.2%}' for v in vals]}")

    print(f"\n已保存 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

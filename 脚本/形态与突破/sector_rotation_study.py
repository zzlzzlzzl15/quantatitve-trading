"""路线 C 的第 1 步: 板块轮动的事件研究 (固定规则, 不选参数)。

## 检验的问题

本仓已验证的两条:
  1. **大盘共振门槛有效且零选择偏误** —— 三层共振 B 组 (板块突破 + 大盘共振)
     +0.898%, t=+17.54, 20,774 事件。关键是它**不含任何可调参数**。
  2. **大盘状态的预测力** —— S3_准备反弹 +1.373% (t=+29.64)、
     S2_缩量见底 +0.570%; 而 **S4_形态突破 -3.327% (t=-21.05)**、
     **S5_趋势中 -1.485% (t=-23.59)**。

把它们组合成一条**固定规则** (不训练、不选参数):

    在 S2_缩量见底 / S3_准备反弹 状态下,
    买"板块底部形态突破"且"大盘同期也有突破"的板块。

## 为什么这次不选参数

之前 `resonance_walkforward.py` 的结论是"大盘状态门槛样本外有害"
(LOO 增量 -0.28% ~ -1.42%)。**那不矛盾** —— 那次是用**训练段去挑最优状态子集**
(7 个状态 128 种组合, 自由度太高, 必然过拟合)。

这次不同: 规则**事先固定**为 S2/S3 (底部区域), 理由是先验的:
  - 底部区域买突破是教科书逻辑
  - S4/S5 的负收益是"追高"的已知坏处
  - **不含任何从数据里学出来的参数** → 没有选择偏误

所以逐年看这条固定规则的表现, 就是干净的样本外检验。

## 对照组

除了固定规则, 还跑:
  - **不限状态** (基线): 证明状态过滤确实加了什么
  - **随机板块对照**: 同一天随机选板块, 排除"只是择时好"
  - **S4/S5 单独**: 量化"追高"的代价

## 输出

`reports/pattern_events/sector_rotation_study.parquet`
    W, 规则, 年份, n, 平均收益, t, 相对基线增量
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)

EVENTS = ROOT / "reports/pattern_events/resonance_events.parquet"
REGIME = ROOT / "reports/market_regime" / "regime_daily.csv"

HORIZON = 10

# 事先固定的规则 (不含任何从数据里学出来的参数)
BOTTOM_STATES = {"S2_缩量见底", "S3_准备反弹"}
CHASE_STATES = {"S4_形态突破", "S5_趋势中"}


def load() -> pl.DataFrame:
    ev = pl.read_parquet(EVENTS).with_columns(pl.col("sector_date").cast(pl.Date))
    reg = pl.read_csv(REGIME, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))
    state = dict(zip(reg["date"].to_list(), reg["state"].to_list()))
    return ev.with_columns(
        pl.col("sector_date").replace_strict(state, default="").alias("state"))


def summarize(d: pl.DataFrame, h: int, label: str) -> dict:
    """按 (板块, 日期) 聚合算 t 值 (样本不独立: 一只股票属 14.5 个板块)。"""
    if d.is_empty():
        return {"label": label, "n": 0}
    agg = (d.group_by(["sector", "sector_date"])
           .agg(pl.col(f"fwd_{h}").mean().alias("r"))
           .select("r").drop_nulls())
    r = agg["r"].to_numpy().astype(float)
    if len(r) < 20:
        return {"label": label, "n": len(r)}
    t = float(r.mean() / (r.std(ddof=1) / len(r) ** 0.5)) if r.std(ddof=1) > 0 else 0.0
    return {"label": label, "n": len(r), "mean": float(r.mean()), "t": t,
            "win": float((r > 0).mean())}


def by_year(d: pl.DataFrame, h: int) -> dict:
    if d.is_empty():
        return {}
    out = {}
    for y, g in d.group_by(pl.col("sector_date").dt.year()):
        agg = (g.group_by(["sector", "sector_date"])
               .agg(pl.col(f"fwd_{h}").mean().alias("r")).select("r").drop_nulls())
        r = agg["r"].to_numpy().astype(float)
        if len(r) < 10:
            continue
        out[int(y[0])] = {
            "n": len(r), "mean": float(r.mean()),
            "t": float(r.mean() / (r.std(ddof=1) / len(r) ** 0.5)) if r.std(ddof=1) > 0 else 0.0,
        }
    return out


def random_sector_control(d: pl.DataFrame, h: int, n_sectors: int,
                          n_iter: int, seed: int = 20240101) -> np.ndarray:
    """随机板块对照: 每个事件日从当日候选板块里随机取 n_sectors 个。

    回答"如果同一天随便买板块, 能不能拿到一样的收益?"
    """
    rng = np.random.default_rng(seed)
    by_day = {}
    for (day, sec), g in d.group_by(["sector_date", "sector"]):
        by_day.setdefault(day, []).append(g[f"fwd_{h}"].drop_nulls().mean())
    days = sorted(by_day.keys())
    if not days:
        return np.array([])
    out = []
    for _ in range(n_iter):
        vals = []
        for day in days:
            pool = [v for v in by_day[day] if v is not None and v == v]
            if not pool:
                continue
            k = min(n_sectors, len(pool))
            pick = rng.choice(len(pool), size=k, replace=False)
            vals.extend(pool[i] for i in pick)
        if vals:
            out.append(float(np.mean(vals)))
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--n-random", type=int, default=300)
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/sector_rotation_study.parquet"))
    args = ap.parse_args()
    t0 = time.time()

    ev = load()
    print(f"共振事件 {ev.height} 行 | W={sorted(ev['W'].unique().to_list())}")
    print(f"日期 {ev['sector_date'].min()} ~ {ev['sector_date'].max()}")

    rows = []
    for h in [int(x) for x in args.horizons.split(",")]:
        print(f"\n{'='*92}\nH = {h} 日\n{'='*92}")
        for W in sorted(ev["W"].unique().to_list()):
            d = ev.filter((pl.col("W") == W) & pl.col("idx_hit"))
            if d.is_empty():
                continue
            # 规则定义
            rules = {
                "基线: 不限状态": pl.lit(True),
                "★ 固定规则: 仅 S2+S3": pl.col("state").is_in(list(BOTTOM_STATES)),
                "对照: 仅 S4+S5 (追高区)": pl.col("state").is_in(list(CHASE_STATES)),
                "对照: 排除 S4+S5": ~pl.col("state").is_in(list(CHASE_STATES)),
            }
            base_mean = None
            for label, cond in rules.items():
                g = d.filter(cond)
                s = summarize(g, h, label)
                if s.get("mean") is None:
                    print(f"  W={W} {label:<26} (样本不足)")
                    continue
                if base_mean is None:
                    base_mean = s["mean"]
                yr = by_year(g, h)
                ytxt = " ".join(f"{y}:{v['mean']:+.2%}" for y, v in sorted(yr.items()))
                pos = sum(1 for v in yr.values() if v["mean"] > 0)
                rows.append({
                    "H": h, "W": W, "规则": label,
                    "n": s["n"], "平均收益": s["mean"], "t": s["t"],
                    "胜率": s.get("win", 0.0),
                    "相对基线增量": s["mean"] - base_mean,
                    "逐年为正": f"{pos}/{len(yr)}",
                    "各年": ytxt,
                    "逐年": yr,
                })
                print(f"  W={W} {label:<26} n={s['n']:>6} 均值 {s['mean']:+.3%} "
                      f"t={s['t']:+6.2f} 增量 {s['mean']-base_mean:+.3%} "
                      f"逐年 {pos}/{len(yr)}  {ytxt}")

            # ── 随机板块对照 (只对固定规则) ──
            g = d.filter(pl.col("state").is_in(list(BOTTOM_STATES)))
            if not g.is_empty():
                # 用事件里实际出现的板块数作为池大小
                n_sec = int(g.group_by("sector_date").agg(pl.len().alias("n"))["n"].median())
                arr = random_sector_control(g, h, max(n_sec, 1), args.n_random)
                if arr.size:
                    real = summarize(g, h, "")["mean"]
                    pct = float((arr < real).mean())
                    rows.append({
                        "H": h, "W": W, "规则": "★ 随机板块对照(中位)",
                        "n": 0, "平均收益": float(np.median(arr)),
                        "t": 0.0, "胜率": 0.0, "相对基线增量": 0.0,
                        "逐年为正": "", "各年": "",
                        "随机分位": pct,
                    })
                    print(f"  W={W} {'随机板块对照(中位)':<26} 中位 {np.median(arr):+.3%} "
                          f"95%分位 {np.percentile(arr,95):+.3%} | "
                          f"真实 {real:+.3%} → 分位 {pct:.0%}")

    res = pl.DataFrame([{k: v for k, v in r.items() if k != "逐年"} for r in rows])
    res.write_parquet(args.out)

    # ══ 剔除最好一年的稳健性检验 ══
    # ⚠️ 这是本仓发现的新过拟合类型: 规则完全没挑参数, 但收益集中在某一年
    #    (板块突破的 93% 收益来自 2024 年 9 月)。walk-forward 抓不到它。
    print(f"\n{'='*92}\n剔除最好一年检验 (时段依赖检查)\n{'='*92}")
    for r in rows:
        if "固定规则" not in r["规则"] or r.get("逐年") is None:
            continue
        yr = {int(k): v for k, v in r["逐年"].items()}
        if len(yr) < 3:
            continue
        # 用"相对基线增量"的逐年值 (更贴近"这个规则有没有用")
        # 逐年字段是 {年: {"n":.., "mean":.., "t":..}} → 取 mean
        base_rows = [x for x in rows if x["规则"].startswith("基线")
                     and x["H"] == r["H"] and x["W"] == r["W"]]
        if not base_rows or not base_rows[0].get("逐年"):
            continue

        def _means(d):
            out = {}
            for k, v in d.items():
                out[int(k)] = v["mean"] if isinstance(v, dict) else float(v)
            return out

        yr_m = _means(r["逐年"])
        base_yr = _means(base_rows[0]["逐年"])
        incr = {y: yr_m.get(y, 0.0) - base_yr.get(y, 0.0) for y in yr_m}
        chk = check_remove_best_year(incr, label=f"H={r['H']} W={r['W']}")
        print(f"  {r['规则']} (H={r['H']}, W={r['W']}): {format_check(chk)}")
        print(f"      逐年增量: " + " ".join(f"{y}:{v:+.2%}" for y, v in sorted(incr.items())))
    print(f"\n已保存 {args.out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

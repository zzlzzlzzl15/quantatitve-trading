"""颈线突破事件检验 (形态 v2) —— 验证颈线理论的四个假设。

H1 breakout 买入是否优于 formed (v1 的底部买入)
H2 大级别 (major/grand) 突破收益是否 > minor
H3 放量突破胜率是否 > 缩量突破
H4 形态高度是否与实际涨幅正相关; 量度目标命中率

口径: breakout 日 (T) 收盘确认 → T+1 开盘买入, 持有 H 日, 含成本 0.31%。
基准: 全市场等权。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
FEE = 0.0011 + 0.002


def load_forward_returns(horizons: list[int]) -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET).with_columns(pl.col("date").cast(pl.Date))
    df = df.with_columns(pl.col("open").shift(-1).over("thscode").alias("next_open"))
    for h in horizons:
        df = df.with_columns(
            (pl.col("close").shift(-(h + 1)).over("thscode") / pl.col("next_open")
             * (1 - FEE) - 1).alias(f"fwd_{h}"))
    return df


def t_stat(a: pl.Series) -> tuple[float, float]:
    a = a.drop_nulls()
    if len(a) < 5 or a.std() == 0:
        return (a.mean() if len(a) else 0.0, 0.0)
    return a.mean(), a.mean() / (a.std() / len(a) ** 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"))
    ap.add_argument("--horizons", default="5,10,20,40")
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]

    ev = pl.read_parquet(args.events).with_columns(pl.col("breakout_date").cast(pl.Date))
    fwd = load_forward_returns(horizons)
    bench = fwd.group_by("date").agg([
        pl.col(f"fwd_{h}").mean().alias(f"bench_{h}") for h in horizons])

    # join 突破事件与突破后的收益 (突破日 = breakout_date)
    df = ev.join(
        fwd.select(["thscode", "date"] + [f"fwd_{h}" for h in horizons]),
        left_on=["symbol", "breakout_date"], right_on=["thscode", "date"], how="inner"
    ).join(bench, left_on="breakout_date", right_on="date", how="left")
    for h in horizons:
        df = df.with_columns((pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))
    print(f"可检验突破事件: {df.height} 条, {df['symbol'].n_unique()} 板块\n")

    # ── H1: breakout 整体超额 (对比 v1 formed 的负 alpha) ──
    print("=" * 70)
    print("H1: 颈线突破买入的超额收益 (v1 formed 买入为负, 看突破是否转正)")
    print("=" * 70)
    print(f"{'方向':6s} {'持有':>4s} {'n':>6s} {'绝对收益':>10s} {'超额':>9s} {'t值':>7s} {'胜率':>6s}")
    for direction in ("bottom", "top"):
        sub = df.filter(pl.col("direction") == direction)
        for h in horizons:
            mean, t = t_stat(sub[f"ex_{h}"])
            win = (sub[f"fwd_{h}"].drop_nulls() > 0).mean()
            print(f"{direction:6s} {h:>4d} {sub.height:>6d} "
                  f"{sub[f'fwd_{h}'].mean():>+9.2%} {mean:>+8.2%} {t:>+7.2f} {win:>5.1%}")

    # ── H2: 级别分组 ──
    print("\n" + "=" * 70)
    print("H2: 大形态 vs 小形态 (20日超额)")
    print("=" * 70)
    for direction in ("bottom", "top"):
        print(f"\n[{direction}]")
        sub = df.filter(pl.col("direction") == direction)
        g = sub.group_by("scale").agg([
            pl.len().alias("n"),
            pl.col("ex_20").mean().round(5).alias("ex_20"),
            pl.col("ex_40").mean().round(5).alias("ex_40"),
            (pl.col("fwd_20") > 0).mean().round(3).alias("win20"),
        ]).sort("scale")
        print(g)

    # ── H3: 放量 vs 缩量 ──
    print("\n" + "=" * 70)
    print("H3: 放量突破 vs 缩量突破 (20日超额)")
    print("=" * 70)
    for direction in ("bottom", "top"):
        sub = df.filter(pl.col("direction") == direction)
        sub = sub.with_columns(pl.col("volume_confirmed").alias("vol_ok"))
        g = sub.group_by("vol_ok").agg([
            pl.len().alias("n"),
            pl.col("ex_20").mean().round(5).alias("ex_20"),
            (pl.col("fwd_20") > 0).mean().round(3).alias("win20"),
        ]).sort("vol_ok")
        print(f"\n[{direction}]")
        print(g)

    # ── H4: 形态高度与实际涨幅; 量度目标命中率 ──
    print("\n" + "=" * 70)
    print("H4: 形态高度的预测力 + 量度目标命中率")
    print("=" * 70)
    for direction in ("bottom", "top"):
        sub = df.filter(pl.col("direction") == direction).drop_nulls("height_pct")
        # 按形态高度分位
        sub = sub.with_columns(pl.col("height_pct").qcut(4, labels=["Q1浅", "Q2", "Q3", "Q4深"]).alias("h_bin"))
        g = sub.group_by("h_bin").agg([
            pl.len().alias("n"),
            pl.col("height_pct").mean().round(4).alias("avg_height"),
            pl.col("ex_20").mean().round(5).alias("ex_20"),
            pl.col("ex_40").mean().round(5).alias("ex_40"),
        ]).sort("h_bin")
        print(f"\n[{direction}] 按形态高度四分位:")
        print(g)
        # 量度目标命中率: 40日内是否到达 target
        # 需要在 forward 数据里查最高价 (近似: 用 breakout 后 40 日最高价)
        # 这里先用 ex_40 与 target 的方向近似
        if direction == "bottom":
            hit = sub.filter(pl.col("fwd_40") > 0).height
        else:
            hit = sub.filter(pl.col("fwd_40") < 0).height
        print(f"  40日方向正确率: {hit}/{sub.height} = {hit/max(sub.height,1):.1%}")

    print("\n" + "=" * 70)
    print("结论判据: H1 底部突破 t>2 且为正 → 颈线买点有效;")
    print("          H2 major/grand > minor → 大形态更可靠;")
    print("          H3 放量胜率更高 → 放量确认有效;")
    print("          H4 深形态超额更大 → 形态高度有预测力。")


if __name__ == "__main__":
    main()

"""形态事件检验 (P5 硬门槛) —— 判断"形态状态"是否携带信息。

检验三个问题 (按 v1.0 决策: 形态只做状态标记, 不做买点):
  1. **相对强度**: 处于底部形态中的标的, 未来 10/20 日收益是否显著优于
     同期"非形态"标的? (相对全市场基准, 剥离大盘涨跌的影响)
  2. **回避有效性**: 处于顶部形态中的标的, 未来收益是否显著更差?
     (若显著更差 → 顶部形态可作为"不开仓"的过滤条件)
  3. **质量分单调性**: 形态质量分与未来收益是否单调?
     (若单调 → 质量分可用于排序打分)

统计口径:
  - 事件日 T 的形态状态 → T+1 开盘买入, 持有 H 日 (T+1+H 收盘卖出), 含成本
  - 基准: 同期全市场等权平均收益 (逐日横截面均值)
  - t 检验: 均值是否显著异于 0 (相对基准的超额)
  - 按年拆分, 检查时间一致性 (避免收益只来自个别年份)

用法:
  .venv/bin/python -m quantlab.patterns.validate_pattern_events \
      --scope sector --events reports/pattern_events/sector_events.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

DATA = ROOT / "external" / "tick-stock-panel" / "data"
SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"

FEE = 0.0011 + 0.002   # 双边成本 + 滑点


def load_sector_forward_returns(horizons: list[int]) -> pl.DataFrame:
    """板块前向收益矩阵: date × symbol, T+1开盘买入持有H日。"""
    df = pl.read_parquet(SECTOR_PARQUET)
    df = df.with_columns([
        pl.col("date").cast(pl.Date),
        pl.col("open").shift(-1).over("thscode").alias("next_open"),
    ])
    out = df.select(["thscode", "date", "open", "close", "next_open"])
    for h in horizons:
        out = out.with_columns(
            (pl.col("close").shift(-(h + 1)).over("thscode") / pl.col("next_open")
             * (1 - FEE) - 1).alias(f"fwd_{h}")
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["sector", "stock"], default="sector")
    ap.add_argument("--events", default=str(ROOT / "reports" / "pattern_events" / "sector_events.parquet"))
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--min-quality", type=float, default=0.3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    horizons = [int(x) for x in args.horizons.split(",")]
    ev = pl.read_parquet(args.events)
    ev = ev.filter(pl.col("quality") >= args.min_quality)
    print(f"事件 {ev.height} 条 (质量分≥{args.min_quality}), "
          f"{ev['symbol'].n_unique()} 标的, {ev['date'].min()} ~ {ev['date'].max()}")

    if args.scope == "sector":
        fwd = load_sector_forward_returns(horizons).rename({"thscode": "symbol"})
    else:
        # 个股: 逐分区读 (只取需要的列), 避免某些分区缺列导致读取失败
        import glob
        frames = []
        for f in sorted(glob.glob(str(DATA / "kline_daily_enriched" / "date=*" / "part.parquet"))):
            try:
                frames.append(pl.read_parquet(f, columns=[
                    "symbol", "date", "open", "close"]))
            except Exception:  # noqa: BLE001
                continue
        fwd = pl.concat(frames, how="vertical_relaxed")
        fwd = fwd.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
        fwd = fwd.with_columns(pl.col("open").shift(-1).over("symbol").alias("next_open"))
        for h in horizons:
            fwd = fwd.with_columns(
                (pl.col("close").shift(-(h + 1)).over("symbol") / pl.col("next_open")
                 * (1 - FEE) - 1).alias(f"fwd_{h}"))

    # 基准: 每日全市场等权收益
    bench = fwd.group_by("date").agg([
        pl.col(f"fwd_{h}").mean().alias(f"bench_{h}") for h in horizons
    ])

    df = ev.join(fwd.select(["symbol", "date"] + [f"fwd_{h}" for h in horizons]),
                 on=["symbol", "date"], how="inner").join(bench, on="date", how="left")

    print(f"匹配到 {df.height} 条可检验事件")

    out_rows = []
    for (direction, pat), grp in df.group_by(["direction", "pattern"]):
        d = direction
        p = pat
        row = {"direction": d, "pattern": p, "n": grp.height}
        for h in horizons:
            ex = grp.select(
                (pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias("ex")
            ).drop_nulls()
            if ex.height < 30:
                row[f"ex_{h}"] = None
                row[f"t_{h}"] = None
                row[f"win_{h}"] = None
                continue
            mean = ex["ex"].mean()
            sd = ex["ex"].std()
            t = mean / (sd / ex.height ** 0.5) if sd > 0 else 0.0
            row[f"ex_{h}"] = round(mean, 5)
            row[f"t_{h}"] = round(t, 2)
            row[f"win_{h}"] = round((ex["ex"] > 0).mean(), 3)
        out_rows.append(row)

    res = pl.DataFrame(out_rows).sort(["direction", "ex_10"], descending=[False, True], nulls_last=True)
    pl.Config.set_tbl_rows(30)
    print("\n=== 各形态相对基准的超额收益 (T+1开盘买入) ===")
    print(res)

    # 逐年稳健性 (以 10 日为例)
    h = 10
    print(f"\n=== 逐年稳健性 ({h}日超额, 按形态) ===")
    df2 = df.with_columns(pl.col("date").dt.year().alias("y"))
    for (d, p), grp in df2.group_by(["direction", "pattern"]):
        yearly = grp.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias("ex")
        ).group_by("y").agg([
            pl.len().alias("n"),
            pl.col("ex").mean().alias("mean_ex"),
        ]).filter(pl.col("n") >= 10).sort("y")
        if yearly.height >= 3:
            pos = yearly.filter(pl.col("mean_ex") > 0).height
            med = yearly["mean_ex"].median()
            print(f"  [{d}] {p:24s} {yearly.height} 年, {pos} 年为正, "
                  f"中位年超额 {med:+.4f}")

    # 质量分单调性
    print(f"\n=== 质量分单调性 ({h}日超额, 按质量分分组) ===")
    for d in ["bottom", "top"]:
        sub = df.filter(pl.col("direction") == d)
        if sub.height < 100:
            continue
        sub = sub.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias("ex")
        )
        binned = sub.with_columns(
            pl.when(pl.col("quality") < 0.4).then(pl.lit("0.3-0.4"))
            .when(pl.col("quality") < 0.5).then(pl.lit("0.4-0.5"))
            .when(pl.col("quality") < 0.6).then(pl.lit("0.5-0.6"))
            .when(pl.col("quality") < 0.7).then(pl.lit("0.6-0.7"))
            .otherwise(pl.lit("0.7+")).alias("qbin")
        ).group_by("qbin").agg([
            pl.len().alias("n"),
            pl.col("ex").mean().alias("mean_ex"),
        ]).sort("qbin")
        print(f"\n  [{d}]")
        print(binned)


if __name__ == "__main__":
    main()

"""按 (形态 × 级别) 逐组检验 —— 评分卡白名单的直接来源。

与 validate_breakouts.py 的分工:
  validate_breakouts.py   —— 检验 4 个总体假设 (H1 买点 / H2 级别 / H3 放量 / H4 高度)
  本脚本                  —— 逐个 (形态, 级别) 组合出 n / ex / t / 胜率, 用于裁定

口径 (与评分卡一致):
  - 突破日 (T) 收盘确认 → T+1 开盘买入, 持有 H 日
  - 含双边成本 0.31% (FEE_BUY 0.11% + FEE_SELL 0.20%)
  - 超额 = 个股/板块绝对收益 - 全市场等权基准 (同日所有板块的平均)
  - t = mean(ex) / (std(ex) / sqrt(n));  |t| > 2 视为显著

用法:
  .venv/bin/python 脚本/形态与突破/validate_pattern_scale.py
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


def t_stat(s: pl.Series) -> tuple[float, float]:
    s = s.drop_nulls()
    if len(s) < 5 or s.std() == 0:
        return (s.mean() if len(s) else 0.0, 0.0)
    return s.mean(), s.mean() / (s.std() / len(s) ** 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events",
                    default=str(ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"))
    ap.add_argument("--horizons", default="5,10,20,40")
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]

    ev = pl.read_parquet(args.events).with_columns(pl.col("breakout_date").cast(pl.Date))
    fwd = load_forward_returns(horizons)
    bench = fwd.group_by("date").agg([
        pl.col(f"fwd_{h}").mean().alias(f"bench_{h}") for h in horizons])

    df = ev.join(
        fwd.select(["thscode", "date"] + [f"fwd_{h}" for h in horizons]),
        left_on=["symbol", "breakout_date"], right_on=["thscode", "date"], how="inner",
    ).join(bench, left_on="breakout_date", right_on="date", how="left")

    for h in horizons:
        df = df.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))

    print(f"可检验突破事件: {df.height} 条, {df['symbol'].n_unique()} 板块\n")

    rows = []
    for (direction, pattern, scale), sub in df.group_by(
            ["direction", "pattern", "scale"], maintain_order=True):
        r = {"direction": direction, "pattern": pattern, "scale": scale, "n": sub.height}
        for h in horizons:
            m, t = t_stat(sub[f"ex_{h}"])
            r[f"ex_{h}"] = m
            r[f"t_{h}"] = t
        r["win20"] = (sub["ex_20"] > 0).mean() if sub.height else 0.0
        rows.append(r)

    out = pl.DataFrame(rows).sort(["direction", "pattern", "scale"])

    # 打印表格
    hdr = f"{'方向':<7}{'形态':<24}{'级别':<7}{'n':>7}"
    for h in horizons:
        hdr += f"{'ex'+str(h):>10}{'t'+str(h):>9}"
    hdr += f"{'胜率20':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in out.iter_rows(named=True):
        line = (f"{r['direction']:<7}{r['pattern']:<24}{r['scale']:<7}{r['n']:>7}")
        for h in horizons:
            line += f"{r[f'ex_{h}'] * 100:>9.2f}%{r[f't_{h}']:>9.2f}"
        line += f"{r['win20']:>9.1%}"
        print(line)

    out_path = ROOT / "reports" / "pattern_events" / "pattern_scale_validation.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path)
    print(f"\n已保存 {out_path}")


if __name__ == "__main__":
    main()

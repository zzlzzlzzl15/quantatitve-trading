"""个股层的 (形态 × 级别) 逐组检验。

与 validate_pattern_scale.py (板块层) 的区别:
  - 数据源: 个股日线 (kline_daily_enriched, 5872 只 × 2010-2026)
  - 基准:   同日**全市场个股等权**平均收益 (不是板块等权)
  - 口径完全一致: 突破日 T 收盘确认 → T+1 开盘买入, 持有 H 日, 含双边成本

个股层是第三层 (个股精选) 的选股依据 —— 只有通过这里的 (形态 × 级别)
组合才会进入个股打分, 和板块层一个规矩。

用法:
  .venv/bin/python 脚本/形态与突破/validate_pattern_scale_stock.py
  .venv/bin/python 脚本/形态与突破/validate_pattern_scale_stock.py --horizons 5,10,20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

KLINE_GLOB = "external/tick-stock-panel/data/kline_daily_enriched/**/*.parquet"
FEE = 0.0011 + 0.002          # 买入 0.11% + 卖出 0.20%
STOCK_EVENTS = ROOT / "reports" / "pattern_events" / "stock_breakouts.parquet"
SHARD_DIR = ROOT / "reports" / "pattern_events" / "stock_breakout_shards"


def load_forward_returns(horizons: list[int]) -> pl.DataFrame:
    """从个股日线算 T+1 开盘买入、持有 H 日的净收益。"""
    df = pl.scan_parquet(str(ROOT / KLINE_GLOB)).select(
        ["symbol", "date", "open", "close"]
    ).collect()
    df = df.with_columns(pl.col("date").cast(pl.Date)).sort(["symbol", "date"])
    df = df.with_columns(pl.col("open").shift(-1).over("symbol").alias("next_open"))
    for h in horizons:
        df = df.with_columns(
            (pl.col("close").shift(-(h + 1)).over("symbol") / pl.col("next_open")
             * (1 - FEE) - 1).alias(f"fwd_{h}")
        )
    return df


def load_events() -> pl.DataFrame:
    """优先读合并后的 stock_breakouts.parquet, 没有则合并分片。"""
    if STOCK_EVENTS.exists():
        return pl.read_parquet(STOCK_EVENTS)
    shards = sorted(SHARD_DIR.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"找不到个股突破事件: {STOCK_EVENTS} 或 {SHARD_DIR}/*.parquet")
    return pl.concat([pl.read_parquet(p) for p in shards], how="vertical_relaxed")


def t_stat(s: pl.Series) -> tuple[float, float]:
    s = s.drop_nulls()
    if len(s) < 5 or s.std() == 0:
        return (s.mean() if len(s) else 0.0, 0.0)
    return s.mean(), s.mean() / (s.std() / len(s) ** 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="5,10,20,40")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]

    ev = load_events().with_columns(pl.col("breakout_date").cast(pl.Date))
    print(f"个股突破事件: {ev.height} 条, {ev['symbol'].n_unique()} 只个股", flush=True)

    fwd = load_forward_returns(horizons)
    print(f"个股日线: {fwd.height} 行, {fwd['symbol'].n_unique()} 只", flush=True)

    # 基准: 同日全市场个股等权
    bench = fwd.group_by("date").agg([
        pl.col(f"fwd_{h}").mean().alias(f"bench_{h}") for h in horizons])

    df = ev.join(
        fwd.select(["symbol", "date"] + [f"fwd_{h}" for h in horizons]),
        left_on=["symbol", "breakout_date"], right_on=["symbol", "date"],
        how="inner", suffix="_px",
    ).join(bench, left_on="breakout_date", right_on="date", how="left")

    for h in horizons:
        df = df.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))

    print(f"可检验突破事件: {df.height} 条\n")

    rows = []
    for key, sub in df.group_by(["direction", "pattern", "scale"], maintain_order=True):
        # ⚠️ polars group_by 的迭代键可能是列表/元组, 要拆开
        direction, pattern, scale = (key if isinstance(key, (list, tuple))
                                     else (key,))
        r = {"direction": direction, "pattern": pattern, "scale": scale,
             "n": sub.height}
        for h in horizons:
            m, t = t_stat(sub[f"ex_{h}"])
            r[f"ex_{h}"] = m
            r[f"t_{h}"] = t
        r["win20"] = (sub["ex_20"] > 0).mean() if sub.height else 0.0
        rows.append(r)

    out = pl.DataFrame(rows).sort(["direction", "pattern", "scale"])

    hdr = f"{'方向':<7}{'形态':<24}{'级别':<7}{'n':>8}"
    for h in horizons:
        hdr += f"{'ex'+str(h):>10}{'t'+str(h):>9}"
    hdr += f"{'胜率20':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in out.iter_rows(named=True):
        line = (f"{r['direction']:<7}{r['pattern']:<24}{r['scale']:<7}{r['n']:>8}")
        for h in horizons:
            line += f"{r[f'ex_{h}'] * 100:>9.2f}%{r[f't_{h}']:>9.2f}"
        line += f"{r['win20']:>9.1%}"
        print(line)

    print("\n(正 t = 跑赢同期全市场个股等权; |t| > 2 视为显著)")

    out_path = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / "stock_pattern_scale_validation.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path)
    print(f"\n已保存 {out_path}")


if __name__ == "__main__":
    main()

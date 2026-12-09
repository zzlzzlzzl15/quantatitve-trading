"""检验: 板块形态买点后, 板块内选股该用动量还是反向?

## 动机

端到端回测 (-66.93%) 显示板块形态信号有效但选股层是负 alpha。
现有选股逻辑是 `momentum_20d + vol_ratio_5d` 降序 —— 即**追板块内涨得最猛的票**。
但底部反转形态的语义是「超跌反弹」, 追高与其矛盾。

本脚本在**板块层事件研究口径**下直接检验:
- 对每个 (板块, 买点日), 取该板块全部成分股
- 按买点日前 20 日动量横截面排名, 分成 5 组 (Q1=最弱 → Q5=最强)
- 算各组未来 H 日相对板块基准的超额收益

如果 Q1 (超跌股) 显著好于 Q5, 说明选股逻辑应该反过来。

## 口径

- 未来收益: close.shift(-(H+1))/next_open*(1-FEE)-1, FEE=0.0031
- 基准: 同板块等权平均
- 不使用未来数据: 动量只用买点日及之前的数据
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
DATA = ROOT / "external/tick-stock-panel/data"
FEE = 0.0011 + 0.002
HORIZONS = (5, 10, 20, 40)
MOM_WINDOW = 20
N_QUANTILES = 5


def load_panel() -> pl.DataFrame:
    """全市场日线 (只需要 symbol/date/close/open)。"""
    parts = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    if not parts:
        raise SystemExit("找不到 kline_daily_enriched 分区")
    frames = []
    for path in parts:
        try:
            frames.append(
                pl.read_parquet(path, columns=["symbol", "date", "open", "close"])
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  跳过 {path.name}: {exc}", file=sys.stderr)
    if not frames:
        raise SystemExit("没有可读的行情分区")
    return pl.concat(frames, how="diagonal_relaxed")


def add_forward_returns(panel: pl.DataFrame, horizons=HORIZONS) -> pl.DataFrame:
    panel = panel.sort(["symbol", "date"])
    out = panel.with_columns(
        (pl.col("close").shift(-1) / pl.col("open")).alias("fwd_open_ret"),
    )
    for h in horizons:
        out = out.with_columns(
            (
                pl.col("close").shift(-(h + 1))
                / pl.col("open").shift(-1)
                * (1 - FEE)
                - 1
            ).alias(f"fwd_{h}"),
        )
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal-dir", default="sector_pattern_signal",
                    help="板块信号表目录 (相对 TSP data 目录): "
                         "v1 = sector_pattern_signal, v2 = sector_pattern_signal_v2")
    args = ap.parse_args()

    print("读取行情 ...")
    panel = add_forward_returns(load_panel())
    print(f"  面板 {panel.height} 行")

    print("读取板块信号与成分 ...")
    sig = (
        pl.read_parquet(DATA / args.signal_dir / "part.parquet")
        .filter(pl.col("pat_entry") == 1)
        .select(["sector", "date", "pat_score"])
        .unique(subset=["sector", "date"])
    )
    cons = pl.read_parquet(DATA / "sector_constituents/part.parquet")
    print(f"  买点事件 {sig.height} 个 | 成分关系 {cons.height} 条")

    print("计算动量与截面排名 ...")
    panel = panel.with_columns(
        (
            (pl.col("close") / pl.col("close").shift(MOM_WINDOW) - 1).over("symbol")
        ).alias("mom20"),
    )
    # 只保留有有效动量与未来收益的行
    panel = panel.filter(pl.col("mom20").is_not_null() & pl.col("fwd_10").is_not_null())
    print(f"  有效面板 {panel.height} 行")

    print("联结板块事件与成分 ...")
    # 成分表的列是 ticker (无交易所后缀); 行情表的 symbol 带后缀。
    # 先把行情的 symbol 归一成 ticker 再联结。
    panel_keyed = panel.with_columns(
        pl.col("symbol").str.replace(r"\..*$", "").alias("ticker")
    )
    joined = (
        sig.join(cons, on="sector", how="inner")
        .with_columns(pl.col("ticker").cast(pl.Utf8))
        .join(
            panel_keyed.select(
                ["ticker", "date", "mom20", *[f"fwd_{h}" for h in HORIZONS]]
            ),
            on=["ticker", "date"],
            how="inner",
        )
    )
    print(f"  联结后 {joined.height} 行")

    # 板块内截面排名 (1=最弱)
    joined = joined.with_columns(
        pl.col("mom20").rank("ordinal").over(["sector", "date"]).alias("mom_rank")
    )
    counts = joined.group_by(["sector", "date"]).agg(pl.len().alias("n"))
    joined = joined.join(counts, on=["sector", "date"], how="left")
    # 板块内至少 5 只股票才做分组
    joined = joined.filter(pl.col("n") >= N_QUANTILES)
    joined = joined.with_columns(
        (
            ((pl.col("mom_rank") - 1) * N_QUANTILES / pl.col("n"))
            .clip(0, N_QUANTILES - 1)
            .cast(pl.Int32)
            .alias("q")
        )
    )
    print(f"  可分组 {joined.height} 行 | 事件 {joined.select(['sector','date']).unique().height} 个")

    print("\n=== 板块形态买点后, 板块内动量分组的前瞻超额收益 ===")
    print("(Q1=板块内最弱(超跌) → Q5=板块内最强(追高))\n")
    for h in HORIZONS:
        # 板块等权基准
        bench = joined.group_by(["sector", "date"]).agg(pl.col(f"fwd_{h}").median().alias("_b"))
        j = joined.join(bench, on=["sector", "date"], how="left").with_columns(
            (pl.col(f"fwd_{h}") - pl.col("_b")).alias("ex")
        )
        rows = []
        for q in range(N_QUANTILES):
            sub = j.filter(pl.col("q") == q)
            if sub.height < 30:
                rows.append((q, sub.height, None, None))
                continue
            ex = sub["ex"]
            t = ex.mean() / (ex.std() / ex.len() ** 0.5) if ex.std() else 0.0
            rows.append((q, sub.height, ex.mean(), t))
        print(f"  H={h:>2} 日:")
        for q, n, m, t in rows:
            if m is None:
                print(f"    Q{q+1}: n={n:<6} (样本不足)")
            else:
                print(f"    Q{q+1}: n={n:<6} 超额 {m*100:+.3f}%  t={t:+.2f}")
        print()

    print("=== 逐年稳定性 (H=10) ===")
    j = joined.join(bench, on=["sector", "date"], how="left").with_columns(
        (pl.col("fwd_10") - pl.col("_b")).alias("ex")
    ).with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 4).alias("year"))
    for year in sorted(j["year"].unique().to_list()):
        line = [f"  {year}:"]
        for q in range(N_QUANTILES):
            sub = j.filter((pl.col("q") == q) & (pl.col("year") == year))
            if sub.height < 15:
                line.append(f"Q{q+1}=n/a")
                continue
            ex = sub["ex"]
            t = ex.mean() / (ex.std() / ex.len() ** 0.5) if ex.std() else 0.0
            line.append(f"Q{q+1}={ex.mean()*100:+.2f}%(t={t:+.1f})")
        print(" ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

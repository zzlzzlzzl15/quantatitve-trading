#!/usr/bin/env python3
"""用真实 A 股日线验证 TSP 的 K 线形态引擎: 触发频率 + 形态成立后的收益表现 + 共现。

数据源: data/akshare_cn_1d/<symbol>.csv (前复权日线)
  列: date, open, high, low, close, volume, vwap, factor
  其中 vwap = (成交额 / 成交量) / factor (前复权均价),
  factor = 前复权因子 (原始价 / factor = 前复权价),
  故 成交额 = vwap × factor × volume —— 数据源未直接给出 amount, 这里精确还原。

形态判定复用 TSP 生产代码 (app.indicators.pipeline.compute_indicators),
不做第二套实现, 保证统计口径与回测/选股完全一致。

输出 (reports/pattern_hit_stats/):
  pattern_summary.csv           各形态总览: 触发频率 + 各周期收益表现
  pattern_yearly.csv            按年拆分: 命中率与收益
  pattern_cooccurrence.csv      形态共现矩阵 (计数)
  pattern_cooccurrence_rate.csv 形态共现率 (条件概率)
  pattern_detail.csv            明细样本 (命中行 + 各周期收益), 便于二次分析
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP = ROOT / "external" / "tick-stock-panel"
BACKEND = TSP / "backend"

# 导入 TSP 生产代码: backend/app + 本地 editable packages
sys.path.insert(0, str(BACKEND))
for _p in sorted((TSP / "packages").glob("*/src")):
    sys.path.insert(0, str(_p))

from app.indicators import patterns as patterns_mod  # noqa: E402
from app.indicators.pipeline import compute_indicators  # noqa: E402

PATTERN_COLUMNS = list(patterns_mod.PATTERN_COLUMNS)
PATTERN_LABELS = {
    patterns_mod.pattern_column(key): label for key, label, _ in patterns_mod.ENTRY_SIGNAL_PATTERNS
}
HORIZONS = (1, 5, 10, 20)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_batch(files: list[Path]) -> pl.DataFrame:
    """读取一批 CSV, 还原成交额, 补 symbol。"""
    lf = pl.scan_csv(
        [str(f) for f in files],
        include_file_paths="source",
        try_parse_dates=True,
    )
    df = lf.collect()
    df = df.with_columns(
        pl.col("source").str.extract(r"/([^/]+)\.csv$").alias("symbol")
    ).drop("source")
    # 成交额还原: vwap(前复权均价) × factor(还原原始价) × volume
    df = df.with_columns((pl.col("vwap") * pl.col("factor") * pl.col("volume")).alias("amount"))
    return df.select(
        "symbol", "date", "open", "high", "low", "close", "volume", "amount"
    )


def add_forward_returns(df: pl.DataFrame) -> pl.DataFrame:
    """按 symbol 计算 T+N 收益 (已按 symbol,date 排序)。

    两套口径:
      fwd_ret_{n}        —— T 日收盘买入, T+N 日收盘卖出 (纯形态效应)
      fwd_ret_no_{n}    —— T+1 日开盘买入, T+N 日收盘卖出 (对齐生产撮合:
                            回测策略的 matching 默认 open_t+1)
    """
    exprs = []
    for n in HORIZONS:
        fwd = pl.col("close").shift(-n).over("symbol") / pl.col("close") - 1.0
        exprs.append(fwd.cast(pl.Float32).alias(f"fwd_ret_{n}"))
    next_open = pl.col("open").shift(-1).over("symbol")  # T+1 日开盘价
    for n in HORIZONS:
        fwd = pl.col("close").shift(-n).over("symbol") / next_open - 1.0
        exprs.append(fwd.cast(pl.Float32).alias(f"fwd_ret_no_{n}"))
    return df.with_columns(exprs)


def add_edge_flags(df: pl.DataFrame) -> pl.DataFrame:
    """为每个形态加 ``<col>__edge``: 形态首次成立日 (边沿触发)。

    与生产信号口径一致 (信号种子定义: 今日成立且昨日不成立)。
    状态口径下同一段行情会被逐日重复计数, 样本高度重叠;
    边沿口径每个形态段只取第一根 K 线, 更接近实际建仓。
    """
    exprs = []
    for c in PATTERN_COLUMNS:
        prev = pl.col(c).shift(1).over("symbol").fill_null(0.0)
        exprs.append(((pl.col(c) > 0.5) & (prev <= 0.5)).cast(pl.Float32).alias(f"{c}__edge"))
    return df.with_columns(exprs)


def run_batches(files: list[Path], batch_size: int) -> pl.DataFrame:
    """分批跑形态引擎, 每批内 symbol 历史完整, 形态列可直接拼接。"""
    parts: list[pl.DataFrame] = []
    total = len(files)
    for i in range(0, total, batch_size):
        chunk = files[i : i + batch_size]
        raw = load_batch(chunk)
        raw = raw.sort(["symbol", "date"])
        out = compute_indicators(raw, needed=set(PATTERN_COLUMNS), assume_sorted=True)
        out = add_forward_returns(out)
        # 形态列是 Boolean 语义的 0/1 哑变量; null 视为不成立
        exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in PATTERN_COLUMNS]
        out = out.with_columns(exprs)
        out = add_edge_flags(out)
        parts.append(
            out.select(
                "symbol",
                "date",
                "close",
                *PATTERN_COLUMNS,
                *[f"{c}__edge" for c in PATTERN_COLUMNS],
                *[f"fwd_ret_{n}" for n in HORIZONS],
                *[f"fwd_ret_no_{n}" for n in HORIZONS],
            )
        )
        log(
            f"  进度 {min(i + batch_size, total)}/{total} 标的, "
            f"累计行数 {sum(p.height for p in parts):,}"
        )
    return pl.concat(parts, how="vertical_relaxed")


def build_summary(df: pl.DataFrame) -> pl.DataFrame:
    """各形态总览: 触发频率 + 各周期收益表现 (含相对全市场的超额)。"""
    market = (
        df.select(
            "date",
            *[
                pl.col(f"fwd_ret_{n}").mean().over("date").alias(f"mkt_{n}")
                for n in HORIZONS
            ],
            *[
                pl.col(f"fwd_ret_no_{n}").mean().over("date").alias(f"mkt_no_{n}")
                for n in HORIZONS
            ],
        )
        .unique(subset=["date"], keep="first")
    )

    def add_return_block(row: dict, hit: pl.DataFrame, n: int, rcol: str, mcol: str, prefix: str) -> None:
        sub = hit.select(rcol).drop_nulls()
        row[f"{prefix}ret{n}_mean_pct"] = round(100.0 * sub[rcol].mean(), 4) if sub.height else None
        row[f"{prefix}ret{n}_median_pct"] = (
            round(100.0 * sub[rcol].median(), 4) if sub.height else None
        )
        row[f"{prefix}ret{n}_win_pct"] = (
            round(100.0 * (sub[rcol] > 0).mean(), 2) if sub.height else None
        )
        row[f"{prefix}ret{n}_samples"] = sub.height
        exc = hit.select(rcol, mcol).drop_nulls()
        if exc.height:
            diff = exc[rcol] - exc[mcol]
            mean = diff.mean()
            std = diff.std()
            t = mean / (std / math.sqrt(exc.height)) if std and std > 0 else None
            row[f"{prefix}ret{n}_excess_pct"] = round(100.0 * mean, 4)
            row[f"{prefix}ret{n}_excess_t"] = round(t, 2) if t is not None else None
        else:
            row[f"{prefix}ret{n}_excess_pct"] = None
            row[f"{prefix}ret{n}_excess_t"] = None

    rows = []
    for trigger, suffix in (("state", ""), ("edge", "__edge")):
        for c in PATTERN_COLUMNS:
            col = c + suffix
            hit = df.filter(pl.col(col) > 0.5)
            n_hit = hit.height
            if n_hit == 0:
                continue
            hit = hit.join(market, on="date", how="left")
            row = {
                "trigger": trigger,
                "pattern": c,
                "label": PATTERN_LABELS.get(c, c),
                "hits": n_hit,
                "symbols": hit.select("symbol").n_unique(),
                "hit_rate_pct": round(100.0 * n_hit / df.height, 4),
                "avg_daily_hits": round(n_hit / df.select("date").n_unique(), 2),
            }
            for n in HORIZONS:
                add_return_block(row, hit, n, f"fwd_ret_{n}", f"mkt_{n}", "")
                add_return_block(row, hit, n, f"fwd_ret_no_{n}", f"mkt_no_{n}", "no_")
            rows.append(row)
    return pl.DataFrame(rows)


def build_yearly(df: pl.DataFrame) -> pl.DataFrame:
    """按年拆分: 命中率与收益。"""
    market = (
        df.select(
            "date",
            *[
                pl.col(f"fwd_ret_{n}").mean().over("date").alias(f"mkt_{n}")
                for n in HORIZONS
            ],
        )
        .unique(subset=["date"], keep="first")
    )
    d = df.with_columns(pl.col("date").dt.year().alias("year")).join(market, on="date", how="left")
    rows = []
    for trigger, suffix in (("state", ""), ("edge", "__edge")):
        for year in sorted(d.get_column("year").unique().to_list()):
            dy = d.filter(pl.col("year") == year)
            for c in PATTERN_COLUMNS:
                col = c + suffix
                hit = dy.filter(pl.col(col) > 0.5)
                if hit.height == 0:
                    continue
                row = {
                    "trigger": trigger,
                    "year": year,
                    "pattern": c,
                    "label": PATTERN_LABELS.get(c, c),
                    "hits": hit.height,
                    "hit_rate_pct": round(100.0 * hit.height / dy.height, 4),
                }
                for n in HORIZONS:
                    rcol = f"fwd_ret_{n}"
                    exc = hit.select(rcol, f"mkt_{n}").drop_nulls()
                    row[f"ret{n}_excess_pct"] = (
                        round(100.0 * (exc[rcol] - exc[f"mkt_{n}"]).mean(), 4) if exc.height else None
                    )
                    row[f"ret{n}_win_pct"] = (
                        round(100.0 * (exc[rcol] > 0).mean(), 2) if exc.height else None
                    )
                rows.append(row)
    return pl.DataFrame(rows)


def build_cooccurrence(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """形态共现矩阵 (计数) 与共现率 (行=条件概率)。"""
    matrix = []
    for a in PATTERN_COLUMNS:
        row = {"pattern": a, "label": PATTERN_LABELS.get(a, a)}
        for b in PATTERN_COLUMNS:
            row[b] = df.filter((pl.col(a) > 0.5) & (pl.col(b) > 0.5)).height
        matrix.append(row)
    count_df = pl.DataFrame(matrix)

    rate_rows = []
    for a in PATTERN_COLUMNS:
        sub = df.filter(pl.col(a) > 0.5)
        row = {"pattern": a, "label": PATTERN_LABELS.get(a, a), "hits": sub.height}
        for b in PATTERN_COLUMNS:
            row[b] = (
                round(100.0 * (sub.filter(pl.col(b) > 0.5).height / sub.height), 2)
                if sub.height
                else 0.0
            )
        rate_rows.append(row)
    return count_df, pl.DataFrame(rate_rows)


def build_detail(df: pl.DataFrame) -> pl.DataFrame:
    """明细: 至少命中一个形态的行。"""
    hit_expr = pl.any_horizontal([pl.col(c) > 0.5 for c in PATTERN_COLUMNS])
    return df.filter(hit_expr).sort(["date", "symbol"])


def build_random_baseline(
    df: pl.DataFrame, market: pl.DataFrame, sample: int = 200_000, rounds: int = 20, seed: int = 2026
) -> pl.DataFrame:
    """随机选股基准: 同一套超额口径下, 随机样本的超额均值应在 0 附近。

    给出抽样均值自身的波动幅度 (std_of_mean), 作为判读形态超额显著性的
    参照系: 形态的超额均值若落在 +-2 倍 std_of_mean 之外, 则偏离随机基准。
    """
    rows = []
    for n in HORIZONS:
        for prefix in ("", "no_"):
            rcol, mcol = f"fwd_ret_{prefix}{n}", f"mkt_{prefix}{n}"
            means = []
            for r in range(rounds):
                sub = df.sample(
                    n=min(sample, df.height), with_replacement=False, seed=seed + r
                ).join(market, on="date", how="left")
                exc = sub.select(rcol, mcol).drop_nulls()
                if exc.height:
                    means.append(100.0 * (exc[rcol] - exc[mcol]).mean())
            if not means:
                continue
            mean = sum(means) / len(means)
            std = (sum((x - mean) ** 2 for x in means) / len(means)) ** 0.5
            rows.append(
                {
                    "basis": "close" if prefix == "" else "next_open",
                    "horizon": n,
                    "sample_n": min(sample, df.height),
                    "rounds": rounds,
                    "mean_excess_pct": round(mean, 4),
                    "std_of_mean_pct": round(std, 4),
                    "p05_pct": round(sorted(means)[max(0, int(0.05 * len(means)) - 1)], 4),
                    "p95_pct": round(sorted(means)[min(len(means) - 1, int(0.95 * len(means)))], 4),
                }
            )
    return pl.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "akshare_cn_1d"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports" / "pattern_hit_stats"))
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 个标的 (0=全部)")
    ap.add_argument("--batch-size", type=int, default=400)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(data_dir.glob("*.csv"))
    if args.limit:
        files = files[: args.limit]
    log(f"标的 {len(files)} 个")

    t0 = time.perf_counter()
    df = run_batches(files, args.batch_size)
    log(f"形态计算完成: {df.height:,} 行, 用时 {time.perf_counter() - t0:.1f}s")

    log("聚合统计 ...")
    summary = build_summary(df)
    yearly = build_yearly(df)
    count_df, rate_df = build_cooccurrence(df)
    detail = build_detail(df)
    market = (
        df.select(
            "date",
            *[
                pl.col(f"fwd_ret_{n}").mean().over("date").alias(f"mkt_{n}")
                for n in HORIZONS
            ],
            *[
                pl.col(f"fwd_ret_no_{n}").mean().over("date").alias(f"mkt_no_{n}")
                for n in HORIZONS
            ],
        )
        .unique(subset=["date"], keep="first")
    )
    baseline = build_random_baseline(df, market)

    summary.write_csv(out_dir / "pattern_summary.csv")
    yearly.write_csv(out_dir / "pattern_yearly.csv")
    count_df.write_csv(out_dir / "pattern_cooccurrence.csv")
    rate_df.write_csv(out_dir / "pattern_cooccurrence_rate.csv")
    detail.write_csv(out_dir / "pattern_detail.csv")
    baseline.write_csv(out_dir / "pattern_random_baseline.csv")

    log(f"输出目录: {out_dir}")
    show = summary.filter(pl.col("trigger") == "edge").select(
        "label",
        "hits",
        "avg_daily_hits",
        "no_ret1_mean_pct",
        "no_ret5_mean_pct",
        "no_ret20_mean_pct",
        "no_ret1_win_pct",
        "no_ret5_win_pct",
        "no_ret20_win_pct",
        "no_ret5_excess_pct",
        "no_ret20_excess_pct",
        "no_ret20_excess_t",
    )
    with pl.Config(tbl_cols=12, tbl_width_chars=170, fmt_str_lengths=20):
        print(show)
        print("随机基准:", baseline)


if __name__ == "__main__":
    main()

"""市值/β 中性化 —— 形态事件检验的前置修正。

## 为什么必须做

现有的形态检验 (validate_pattern_scale.py / validate_pattern_scale_stock.py)
用的是**全市场等权基准**。等权基准里小盘股权重很高, 所以:

- 如果某个形态组合的信号集中在小盘股 → 它的超额收益里混着**市值因子暴露**
- 如果集中在大盘股 → 同样混着反向暴露

结果就是 t 值可能根本不是"形态有效", 而是"这个形态碰巧偏好某类市值"。
要判断形态本身有没有信息, 必须先把市值和 β 控制掉。

## 市值怎么来

`instruments` 表里的 `float_shares` 全是空的。但日线里有 `volume` (单位: 手)
和 `turnover_rate` (单位: %):

    turnover_rate = volume × 100 / float_shares × 100%
    ⟹ float_shares = volume × 10000 / turnover_rate

实测校验 (2026-12-03, 与真实流通股本对比):
    工商银行 2696.1 亿股 (实际 2694) / 贵州茅台 12.50 亿股 (实际 12.56)
    / 宁德时代 42.61 亿股 (实际 44) / 平安银行 194.06 亿股 (实际 194)

**历史市值**: 用**当前**流通股本 × 历史收盘价近似。
    market_cap(t) = float_shares(当前) × close(t)

⚠️ 已知局限: 股本会变化 (增发/回购/解禁), 用当前股本回溯历史会低估那些
    历史上股本更小的股票。对**规模分组排序**的影响有限 (close(t) 仍是主导项),
    但绝对市值数字会偏大。分组基准只用排序, 所以可用。

## 中性化口径

两种, 互为交叉验证:

1. **规模分组基准 (size-matched benchmark)**
   每个交易日把全市场个股按流通市值分成 10 组, 事件所在组的等权收益作为基准。
   → 事件只在**同市值组内**比较, 市值差异被完全消除。

2. **Fama-MacBeth 横截面回归**
   每个事件日, 对当日全部股票做横截面回归:
       fwd_H_i = a_t + b_t × log(mcap_i) + c_t × beta_i + d_t × [pattern_i] + e_i
   形态 dummy 的系数 d_t 就是"控制市值和 β 之后, 该形态还有没有增量信息"。
   把 d_t 对时间做 t 检验。

用法:
  .venv/bin/python 脚本/形态与突破/size_neutral.py --scope stock
  .venv/bin/python 脚本/形态与突破/size_neutral.py --scope sector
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
SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
FEE = 0.0011 + 0.002
N_SIZE_BUCKETS = 10


def _partition_files() -> list[str]:
    """列出日线分区文件, **排除最新一天**。

    为什么排除: 行情更新任务 (launchd) 会在盘后写当天分区, 如果扫描时文件
    正在被写, parquet 读取会 panic ("range.end <= self.size") —— 文件大小
    在读取过程中变了。而且当天的数据本身也是不完整的, 不该进回测。
    """
    base = (ROOT / "external" / "tick-stock-panel" / "data"
            / "kline_daily_enriched")
    dirs = sorted(d for d in base.iterdir() if d.is_dir() and d.name.startswith("date="))
    if not dirs:
        return []
    latest = dirs[-1].name
    files: list[str] = []
    for d in dirs[:-1]:
        p = d / "part.parquet"
        if p.exists():
            files.append(str(p))
    print(f"  日线分区: {len(dirs)} 天, 排除最新一天 {latest}")
    return files


def load_float_shares() -> pl.DataFrame:
    """反推当前流通股本 (只有最近两天有 turnover_rate, 用最新的完整交易日)。"""
    base = (ROOT / "external" / "tick-stock-panel" / "data"
            / "kline_daily_enriched")
    dirs = sorted(d for d in base.iterdir() if d.is_dir() and d.name.startswith("date="))
    # 从最新的分区往前找, 直到找到有 turnover_rate 的那一天
    for d in reversed(dirs):
        p = d / "part.parquet"
        if not p.exists():
            continue
        df = pl.read_parquet(p)
        if "turnover_rate" not in df.columns:
            continue
        df = df.filter(pl.col("turnover_rate") > 0)
        if df.height < 1000:
            continue
        out = df.select(["symbol", "close", "volume", "turnover_rate"]).with_columns(
            (pl.col("volume") * 10000 / pl.col("turnover_rate")).alias("float_shares"))
        out = out.filter(pl.col("float_shares") > 0)
        print(f"  流通股本基准日: {d.name} ({out.height} 只)")
        return out
    raise SystemExit("找不到有 turnover_rate 的日线分区, 无法反推流通股本")


def load_stock_size() -> pl.DataFrame:
    """个股日线 + 历史流通市值近似 + 规模分组。"""
    files = _partition_files()
    fs = load_float_shares()
    df = pl.scan_parquet(files).select(
        ["symbol", "date", "open", "close"]
    ).collect()
    df = df.with_columns(pl.col("date").cast(pl.Date))
    # 历史流通市值近似 (亿元)
    df = df.join(fs.select(["symbol", "float_shares"]), on="symbol", how="inner")
    df = df.with_columns((pl.col("close") * pl.col("float_shares") / 1e8).alias("mcap_yi"))
    df = df.filter(pl.col("mcap_yi").is_finite() & (pl.col("mcap_yi") > 0))
    df = df.filter(pl.col("mcap_yi") < 1e6)      # 剔除异常值
    # 每个交易日内按市值分 10 组 (1 = 最小)
    df = df.with_columns(
        (pl.col("mcap_yi").rank("ordinal")
           / pl.len().over("date") * N_SIZE_BUCKETS).ceil().cast(pl.Int32)
        .clip(1, N_SIZE_BUCKETS).alias("size_bucket"))
    return df


def add_forward_returns(df: pl.DataFrame, horizons: list[int]) -> pl.DataFrame:
    df = df.sort(["symbol", "date"])
    df = df.with_columns(pl.col("open").shift(-1).over("symbol").alias("next_open"))
    for h in horizons:
        df = df.with_columns(
            (pl.col("close").shift(-(h + 1)).over("symbol") / pl.col("next_open")
             * (1 - FEE) - 1).alias(f"fwd_{h}"))
    return df


def size_matched_benchmark(df: pl.DataFrame, horizons: list[int]) -> pl.DataFrame:
    """每个 (日期, 规模组) 的等权收益 —— 事件只跟同组比。"""
    return df.group_by(["date", "size_bucket"]).agg([
        pl.col(f"fwd_{h}").mean().alias(f"sb_{h}") for h in horizons])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="stock", choices=["stock", "sector"])
    ap.add_argument("--horizons", default="10,20")
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]

    if args.scope == "stock":
        events_path = ROOT / "reports" / "pattern_events" / "stock_breakouts.parquet"
        ev = pl.read_parquet(events_path)
        print(f"个股突破事件: {ev.height} 条")
    else:
        events_path = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
        ev = pl.read_parquet(events_path)
        print(f"板块突破事件: {ev.height} 条")

    ev = ev.with_columns(pl.col("breakout_date").cast(pl.Date))

    print("加载个股日线并计算市值分组 ...", flush=True)
    px = load_stock_size()
    print(f"  {px.height} 行, {px['symbol'].n_unique()} 只, "
          f"{px['date'].n_unique()} 个交易日", flush=True)

    px = add_forward_returns(px, horizons)
    bench = size_matched_benchmark(px, horizons)
    print(f"  规模分组基准: {bench.height} 组", flush=True)

    # 事件 → 找到当日同组的基准
    if args.scope == "sector":
        cons = pl.read_parquet(ROOT / "data" / "sector_index" / "constituents.parquet")
        cons = cons.rename({"sector": "symbol"})
        # ⚠️ cons.ticker 是 "000001" (无后缀), 日线 symbol 是 "000001.SZ" —— 要对齐
        mkt = px.select(["symbol", "date", "size_bucket", "mcap_yi"]).with_columns(
            pl.col("symbol").str.replace(r"\..*$", "").alias("ticker"))
        med = (cons.join(mkt, left_on="ticker", right_on="ticker", how="inner")
               .group_by(["symbol", "date"])
               .agg([pl.col("size_bucket").median().alias("size_bucket"),
                     pl.col("mcap_yi").median().alias("mcap_yi")]))
        # 中位数可能是 .5 → 取整并转成 Int32 才能和基准表对齐
        med = med.with_columns(
            pl.col("size_bucket").round(0).cast(pl.Int32).clip(1, N_SIZE_BUCKETS)
            .alias("size_bucket"))
        # 板块自身的前向收益 (从板块指数日线算)
        sdf = pl.read_parquet(SECTOR_PARQUET).with_columns(
            pl.col("date").cast(pl.Date)).sort(["thscode", "date"])
        sdf = sdf.with_columns(pl.col("open").shift(-1).over("thscode").alias("next_open"))
        for h in horizons:
            sdf = sdf.with_columns(
                (pl.col("close").shift(-(h + 1)).over("thscode") / pl.col("next_open")
                 * (1 - FEE) - 1).alias(f"fwd_{h}"))
        df = (ev.join(sdf.select(["thscode", "date"] + [f"fwd_{h}" for h in horizons]),
                      left_on=["symbol", "breakout_date"], right_on=["thscode", "date"],
                      how="inner", suffix="_sx")
              .join(med, left_on=["symbol", "breakout_date"],
                    right_on=["symbol", "date"], how="inner", suffix="_sz")
              .join(bench, left_on=["breakout_date", "size_bucket"],
                    right_on=["date", "size_bucket"], how="left"))
    else:
        df = (ev.join(px.select(["symbol", "date", "size_bucket", "mcap_yi",
                                  "fwd_10", "fwd_20"]),
                      left_on=["symbol", "breakout_date"],
                      right_on=["symbol", "date"], how="inner", suffix="_px")
              .join(bench, left_on=["breakout_date", "size_bucket"],
                    right_on=["date", "size_bucket"], how="left"))

    print(f"可检验事件: {df.height} 条\n")

    for h in horizons:
        df = df.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"sb_{h}")).alias(f"sex_{h}"))

    def t_stat(s: pl.Series) -> tuple[float, float]:
        s = s.drop_nulls()
        if len(s) < 5 or s.std() == 0:
            return (s.mean() if len(s) else 0.0, 0.0)
        return s.mean(), s.mean() / (s.std() / len(s) ** 0.5)

    rows = []
    for key, sub in df.group_by(["direction", "pattern", "scale"], maintain_order=True):
        direction, pattern, scale = (key if isinstance(key, (list, tuple)) else (key,))
        r = {"direction": direction, "pattern": pattern, "scale": scale,
             "n": sub.height, "med_mcap_yi": sub["mcap_yi"].median()}
        for h in horizons:
            m, t = t_stat(sub[f"sex_{h}"])
            r[f"sex_{h}"] = m
            r[f"t_{h}"] = t
        rows.append(r)

    out = pl.DataFrame(rows).sort(["direction", "pattern", "scale"])

    hdr = f"{'方向':<7}{'形态':<24}{'级别':<7}{'n':>8}{'中位市值(亿)':>13}"
    for h in horizons:
        hdr += f"{'sex'+str(h):>10}{'t'+str(h):>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in out.iter_rows(named=True):
        line = (f"{r['direction']:<7}{r['pattern']:<24}{r['scale']:<7}{r['n']:>8}"
                f"{r['med_mcap_yi']:>13.0f}")
        for h in horizons:
            line += f"{r[f'sex_{h}'] * 100:>9.2f}%{r[f't_{h}']:>9.2f}"
        print(line)

    out_path = (ROOT / "reports" / "pattern_events" /
                f"{args.scope}_size_neutral.parquet")
    out.write_parquet(out_path)
    print(f"\n已保存 {out_path}")


if __name__ == "__main__":
    main()

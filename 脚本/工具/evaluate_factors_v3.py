#!/usr/bin/env python3
"""因子评估 v3 —— 修正池内排名方向 + 双成交口径 + 正确样本内外切分。

修正的 bug
----------
v2 (脚本/工具/analyze_factor_layers2.py) 的排名链是:

    rank = score.rank("average").over("date")      # 全市场排名: 值越小 = 因子越小
    pick = rank.rank("ordinal").over("date")       # 再做一次【升序】ordinal 排名
                                                  #   → pick=1 是「全市场该因子最小」的一批

结论: v2 选出来的是 **因子值最小** 的股票组, 与「按因子降序取 top N」的意图
完全相反。已用实证确认 —— v2 选出的 top5 全部是 amount_mean_20d = 0.50 亿
(池内下限), 而引擎买的是 38.78 亿, 两者重合度仅 0.1%。
⇒ v2 得出的所有因子结论均作废, 必须重做。

v3 的正确写法:

    _score = 池内因子值 (池外置 null)
    rank   = _score.rank("ordinal", descending=True).over("date")  # 池内降序, 1 = 因子最大
    pick   = rank <= top_n

并在每次输出里打印「选中组 vs 池内全组」的因子均值做 **方向自检**:
若方向正确, 选中组均值必须显著偏离池内均值且符号符合预期。

其他修正
--------
* 样本内外切分: v2 用 ``(None, split), (split, split), (split, ...)`` 三元组,
  第二个分支 ``elif seg == split`` 永远命中, 「样本外」分支不可达 —— 输出里
  内/外数值完全相同就是证据。v3 用显式标签列表。
* 数据排序: 窗口函数 (rolling/shift) 依赖组内顺序, v3 强制按 (symbol, date)
  排序后再算, 避免 rolling 在乱序数据上静默出错。
* 成交口径: 同时给「次日开盘」(与引擎 open_t+1 一致) 与「当日收盘」两套结果。

用法:
    python 脚本/工具/evaluate_factors_v3.py
    python 脚本/工具/evaluate_factors_v3.py --top-n 5 --horizon 10 --rebalance 10
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
ENRICHED = ROOT / "external" / "tick-stock-panel" / "data" / "kline_daily_enriched"

SOURCE_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume", "amount", "raw_close",
]

ROUND_TRIP_COST = 0.0035  # 佣金 0.025%×2 + 印花税 0.05% + 滑点 10bp×2
TRADING_DAYS = 252

# 因子定义: (名称, 方向说明)。方向由 --directions 决定是否两个都测。
FACTORS: dict[str, str] = {
    "amt20": "20日均成交额(亿元) — 流动性",
    "amt_ratio5": "当日成交额/前5日均额-1 — 量能放大",
    "mom20": "20日动量 (close/close.shift(20)-1)",
    "rev5": "5日反转 (close/close.shift(5)-1)",
    "ma_dist20": "价格相对20日均线偏离度",
    "pos240": "240日区间位置 (0~1)",
    "vol20": "年化波动率(20日)",
    "price": "原始价 (低价股效应)",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_panel(start: str, end: str) -> pl.DataFrame:
    t0 = time.time()
    frames: list[pl.DataFrame] = []
    for path in sorted(ENRICHED.glob("date=*/part.parquet")):
        day = path.parent.name.removeprefix("date=")
        if day < start or day > end:
            continue
        df = pl.read_parquet(path, columns=SOURCE_COLUMNS)
        if not df.is_empty():
            frames.append(df)
    log(f"读取 {len(frames)} 个分区, {time.time() - t0:.1f}s")
    df = pl.concat(frames, how="vertical_relaxed")
    log(f"  原始 {df.height:,} 行; 按 (symbol, date) 排序 …")
    t0 = time.time()
    df = df.sort(["symbol", "date"])
    log(f"  排序完成 {time.time() - t0:.1f}s")
    return df


def add_factors(df: pl.DataFrame) -> pl.DataFrame:
    """全部因子只向后看 (T 日的值不含 T+1 及以后)。"""
    sym = pl.col("symbol")
    close = pl.col("close")
    amount = pl.col("amount")

    ret1 = close / close.shift(1).over(sym) - 1.0
    amt20 = (amount / 1e8).rolling_mean(20).over(sym)
    ma20 = close.rolling_mean(20).over(sym)
    lo240 = close.rolling_min(240).over(sym)
    hi240 = close.rolling_max(240).over(sym)
    vol20 = ret1.rolling_std(20).over(sym) * (TRADING_DAYS ** 0.5)
    amt_prev5 = (amount.shift(1).over(sym) / 1e8).rolling_mean(5).over(sym)

    return df.with_columns([
        amt20.cast(pl.Float32).alias("amt20"),
        ((amount / 1e8) / amt_prev5 - 1.0).cast(pl.Float32).alias("amt_ratio5"),
        (close / close.shift(20).over(sym) - 1.0).cast(pl.Float32).alias("mom20"),
        (close / close.shift(5).over(sym) - 1.0).cast(pl.Float32).alias("rev5"),
        (close / ma20 - 1.0).cast(pl.Float32).alias("ma_dist20"),
        ((close - lo240) / (hi240 - lo240).clip(lower_bound=1e-6)).cast(pl.Float32).alias("pos240"),
        vol20.cast(pl.Float32).alias("vol20"),
        pl.col("raw_close").cast(pl.Float32).alias("price"),
    ])


def add_forwards(df: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """两套成交口径的前视收益。

    口径 A (收盘):   信号日 T 收盘买入 → T+h 收盘卖出        (理想化, 实盘做不到)
    口径 B (次日开盘): 信号日 T 的次日开盘买入 → T+h+1 开盘卖出 (与引擎 open_t+1 一致)
    """
    sym = pl.col("symbol")
    return df.with_columns([
        (pl.col("close").shift(-horizon).over(sym) / pl.col("close") - 1.0)
        .cast(pl.Float32).alias("fwd_close"),
        (pl.col("open").shift(-(horizon + 1)).over(sym)
         / pl.col("open").shift(-1).over(sym) - 1.0).cast(pl.Float32).alias("fwd_open"),
    ])


def add_pool_flag(df: pl.DataFrame, max_price: float, min_amount: float,
                  max_vol: float) -> pl.DataFrame:
    """小资金股票池: 买得起 1 手 + 流动性下限 + 波动上限。"""
    return df.with_columns(
        (
            (pl.col("raw_close") > 0)
            & (pl.col("raw_close") <= max_price)
            & (pl.col("amt20") >= min_amount)
            & (pl.col("vol20") <= max_vol)
        ).alias("in_pool")
    )


def add_day_index(df: pl.DataFrame) -> pl.DataFrame:
    days = df["date"].unique().sort()
    mp = {d: i for i, d in enumerate(days.to_list())}
    return df.with_columns(pl.col("date").replace_strict(mp).alias("day_idx"))


def add_pool_rank(df: pl.DataFrame, factor: str, descending: bool) -> pl.DataFrame:
    """**池内**截面降序排名: rank=1 表示该因子在池内最大 (descending=True)。"""
    col = f"_rk_{factor}_{'d' if descending else 'a'}"
    df = df.with_columns(
        pl.when(pl.col("in_pool")).then(pl.col(factor)).otherwise(None).alias("_f")
    )
    df = df.with_columns(
        pl.col("_f").rank("ordinal", descending=descending).over("date").alias(col)
    )
    return df.drop("_f")


def segment(df: pl.DataFrame, lo: str | None, hi: str | None) -> pl.DataFrame:
    mask = pl.lit(True)
    if lo:
        mask = mask & (pl.col("date") >= date.fromisoformat(lo))
    if hi:
        mask = mask & (pl.col("date") <= date.fromisoformat(hi))
    return df.filter(mask)


def evaluate(df: pl.DataFrame, rank_col: str, factor: str, leg: str,
             top_n: int, horizon: int, rebalance: int) -> dict:
    """在调仓日取 rank<=top_n 的股票, 统计持有期收益。"""
    sub = df.filter(
        pl.col(rank_col).is_not_null()
        & pl.col(leg).is_not_null()
        & (pl.col("day_idx") % rebalance == 0)
    )
    if sub.is_empty():
        return {}
    picked = sub.filter(pl.col(rank_col) <= top_n)
    if picked.is_empty():
        return {}

    # 方向自检: 选中组因子均值 vs 池内全组因子均值
    pool = sub.select(pl.col(factor).mean()).item()
    picked_fac = picked.select(pl.col(factor).mean()).item()

    daily = picked.group_by("date").agg(pl.col(leg).mean().alias("ret"))
    rets = daily["ret"].drop_nulls()
    if rets.is_empty():
        return {}
    net = rets - ROUND_TRIP_COST
    return {
        "n_periods": rets.len(),
        "gross_mean": float(rets.mean()),
        "net_mean": float(net.mean()),
        "net_annual": float(net.mean() * (TRADING_DAYS / horizon)),
        "net_win": float((net > 0).mean()),
        "fac_picked": float(picked_fac) if picked_fac is not None else float("nan"),
        "fac_pool": float(pool) if pool is not None else float("nan"),
    }


def pool_benchmark(df: pl.DataFrame, leg: str, top_n: int, horizon: int,
                   rebalance: int) -> dict:
    """池内等权基准 (不排序): 每个调仓日取池内全部股票的平均收益。"""
    sub = df.filter(pl.col("in_pool") & pl.col(leg).is_not_null()
                    & (pl.col("day_idx") % rebalance == 0))
    if sub.is_empty():
        return {}
    daily = sub.group_by("date").agg(pl.col(leg).mean().alias("ret"))
    rets = daily["ret"].drop_nulls()
    if rets.is_empty():
        return {}
    net = rets - ROUND_TRIP_COST
    return {"n_periods": rets.len(), "net_mean": float(net.mean()),
            "net_annual": float(net.mean() * (TRADING_DAYS / horizon)),
            "net_win": float((net > 0).mean())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--split", default="2019-01-01")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--rebalance", type=int, default=10)
    parser.add_argument("--max-price", type=float, default=50.0)
    parser.add_argument("--min-amount-yi", type=float, default=0.5)
    parser.add_argument("--max-annual-vol", type=float, default=1.0)
    parser.add_argument("--factors", default="amt20,amt_ratio5,mom20,rev5,ma_dist20,pos240,vol20,price")
    parser.add_argument("--legs", default="open,close")
    args = parser.parse_args()

    df = load_panel(args.start, args.end)
    df = add_factors(df)
    df = add_forwards(df, args.horizon)
    df = add_pool_flag(df, args.max_price, args.min_amount_yi, args.max_annual_vol)
    df = add_day_index(df)

    factors = [f.strip() for f in args.factors.split(",") if f.strip()]
    legs = [("open", "fwd_open", "B 次日开盘(引擎口径)"),
            ("close", "fwd_close", "A 当日收盘(理想化)")]

    # 池内 rank 列 (每因子两个方向)
    for fac in factors:
        df = add_pool_rank(df, fac, descending=True)
        df = add_pool_rank(df, fac, descending=False)

    log("")
    log(f"池内行数 {df.filter(pl.col('in_pool')).height:,} / 全量 {df.height:,}")
    log(f"参数 top{args.top_n} 持有{args.horizon}日 每{args.rebalance}日调仓 "
        f"价≤{args.max_price} 额≥{args.min_amount_yi}亿 波动≤{args.max_annual_vol}")
    log(f"样本内 < {args.split} / 样本外 ≥ {args.split}")

    for leg_key, leg_col, leg_label in legs:
        log("")
        log("═" * 122)
        log(f"成交口径 {leg_label}  (年化 = 扣成本单期均值 × {TRADING_DAYS / args.horizon:.1f})")
        log("═" * 122)
        header = (f"{'因子':<12}{'方向':<8}{'区间':<8}{'期数':>6}{'毛均值':>10}"
                  f"{'扣成本':>10}{'年化':>10}{'胜率':>8}   方向自检(选中/池内)")
        log(header)
        for fac in factors:
            for desc, tag in ((True, "大优先"), (False, "小优先")):
                rk = f"_rk_{fac}_{'d' if desc else 'a'}"
                for lo, hi, seg_label in (
                    (None, None, "全样本"),
                    (None, args.split, "样本内"),
                    (args.split, None, "样本外"),
                ):
                    d = segment(df, lo, hi)
                    st = evaluate(d, rk, fac, leg_col, args.top_n, args.horizon, args.rebalance)
                    if not st:
                        continue
                    fac_txt = f"{st['fac_picked']:.4g} / {st['fac_pool']:.4g}"
                    log(f"{fac:<12}{tag:<8}{seg_label:<8}{st['n_periods']:>6}"
                        f"{st['gross_mean']:>9.2%}{st['net_mean']:>10.2%}"
                        f"{st['net_annual']:>10.1%}{st['net_win']:>8.1%}   {fac_txt}")
            log("")

    log("")
    log("═" * 122)
    log("池内等权基准 (不排序, 只扣成本) —— 任何因子组合都必须跑赢它才算有效")
    log("═" * 122)
    for leg_key, leg_col, leg_label in legs:
        for lo, hi, seg_label in (
            (None, None, "全样本"),
            (None, args.split, "样本内"),
            (args.split, None, "样本外"),
        ):
            d = segment(df, lo, hi)
            st = pool_benchmark(d, leg_col, args.top_n, args.horizon, args.rebalance)
            if not st:
                continue
            log(f"  {leg_label:<26}{seg_label:<8} 期数 {st['n_periods']:>6}  "
                f"扣成本均值 {st['net_mean']:+.3%}  年化 {st['net_annual']:+.1%}  "
                f"胜率 {st['net_win']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

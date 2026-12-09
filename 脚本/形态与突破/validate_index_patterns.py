"""指数级形态的择时价值检验 —— 圆弧底能否改进大盘状态机。

问题: 当前状态机用"均线 + 量能 + 位置"判底 (S2 缩量见底)。
      形态级确认 (圆弧底) 是否提供了增量信息?

检验:
  1. **前瞻收益**: 圆弧底成立日之后, 指数未来 10/20/60 日收益 vs 非形态期基准
  2. **与现有状态的关系**: 圆弧底 vs 现有 S2/S3 的重合度与互补性
     (若高度重合 → 无增量, 只是换个说法; 若互补 → 可作为额外确认)
  3. **对状态机的改进**: 用形态确认后, S2/S3 状态下指数的收益是否更好?

口径: 形态成立日 T → T+1 开盘买入, 持有 H 日; 与"无形态"的日子对比。
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

IDX_DIR = ROOT / "data" / "akshare_cn_1d"
REGIME_CSV = ROOT / "reports" / "market_regime" / "regime_daily.csv"
PATTERN_PARQUET = ROOT / "reports" / "pattern_events" / "index_patterns.parquet"

INDEXES = {"SH000001": "上证指数", "SZ399001": "深证成指", "SZ399006": "创业板指"}
FEE = 0.0011


def main() -> None:
    pat = pl.read_parquet(PATTERN_PARQUET)
    reg = pl.read_csv(REGIME_CSV, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))

    print("=== 1. 圆弧底/顶的前瞻收益 (T+1开盘买入) ===")
    rows = []
    for code, label in INDEXES.items():
        df = pl.read_csv(IDX_DIR / f"{code}.csv", columns=["date", "open", "close"])
        df = df.with_columns(pl.col("date").str.to_date()).sort("date")
        df = df.with_columns(pl.col("open").shift(-1).alias("next_open"))
        for h in (10, 20, 60):
            df = df.with_columns(
                (pl.col("close").shift(-(h + 1)) / pl.col("next_open")
                 * (1 - FEE) - 1).alias(f"fwd_{h}"))
        df = df.with_columns(pl.lit(label).alias("index_name"))

        for pname in ("圆弧底", "圆弧顶"):
            pset = set(pat.filter((pl.col("index") == code) & (pl.col("pattern") == pname))["date"].to_list())
            d = df.with_columns(
                pl.col("date").is_in(pset).alias("in_pattern"))
            for h in (10, 20, 60):
                a = d.filter(pl.col("in_pattern"))[f"fwd_{h}"].drop_nulls()
                b = d.filter(~pl.col("in_pattern"))[f"fwd_{h}"].drop_nulls()
                if len(a) < 5 or len(b) < 20:
                    continue
                diff = a.mean() - b.mean()
                sd = (a.std() ** 2 / len(a) + b.std() ** 2 / len(b)) ** 0.5
                rows.append({
                    "index": label, "pattern": pname, "horizon": h,
                    "n_pattern": len(a),
                    "ret_pattern": round(a.mean(), 4),
                    "ret_other": round(b.mean(), 4),
                    "diff": round(diff, 4),
                    "t": round(diff / sd, 2) if sd > 0 else None,
                    "win_pattern": round((a > 0).mean(), 3),
                })
    res = pl.DataFrame(rows)
    pl.Config.set_tbl_rows(30)
    print(res)

    print("\n=== 2. 圆弧底与现有状态的重合度 ===")
    # 上证 + 深证 + 创业板 是否有圆弧底 (三指数共振思路)
    bottoms = {}
    for code, label in INDEXES.items():
        bottoms[label] = set(pat.filter((pl.col("index") == code) &
                                         (pl.col("pattern") == "圆弧底"))["date"].to_list())
    reg2 = reg.with_columns([
        pl.col("date").is_in(bottoms["上证指数"]).alias("sh_round_bottom"),
        pl.col("date").is_in(bottoms["深证成指"]).alias("sz_round_bottom"),
        pl.col("date").is_in(bottoms["创业板指"]).alias("cyb_round_bottom"),
    ])
    reg2 = reg2.with_columns(
        (pl.col("sh_round_bottom").cast(pl.Int8) + pl.col("sz_round_bottom").cast(pl.Int8)
         + pl.col("cyb_round_bottom").cast(pl.Int8)).alias("n_round_bottom")
    )
    print("圆弧底个数分布 (0~3):")
    print(reg2.group_by("n_round_bottom").agg([
        pl.len().alias("天数"),
        pl.col("state").mode().first().alias("最常见状态"),
    ]).sort("n_round_bottom"))
    print("\n有圆弧底时的状态分布:")
    print(reg2.filter(pl.col("n_round_bottom") > 0).group_by("state").agg(
        pl.len().alias("天数")).sort("天数", descending=True))
    print("\n无圆弧底时的状态分布:")
    print(reg2.filter(pl.col("n_round_bottom") == 0).group_by("state").agg(
        pl.len().alias("天数")).sort("天数", descending=True))

    print("\n=== 3. 形态确认能否改进 S2/S3 的择时 ===")
    # 在 S2/S3 状态下, 有/无圆弧底确认的指数前瞻收益对比
    df = pl.read_csv(IDX_DIR / "SH000001.csv", columns=["date", "open", "close"])
    df = df.with_columns(pl.col("date").str.to_date()).sort("date")
    df = df.with_columns(pl.col("open").shift(-1).alias("next_open"))
    for h in (20, 60):
        df = df.with_columns(
            (pl.col("close").shift(-(h + 1)) / pl.col("next_open") * (1 - FEE) - 1).alias(f"fwd_{h}"))
    m = df.join(reg2.select(["date", "state", "n_round_bottom"]), on="date", how="inner")
    for st in ("S2_缩量见底", "S3_准备反弹"):
        sub = m.filter(pl.col("state") == st)
        if sub.height < 20:
            continue
        for h in (20, 60):
            a = sub.filter(pl.col("n_round_bottom") > 0)[f"fwd_{h}"].drop_nulls()
            b = sub.filter(pl.col("n_round_bottom") == 0)[f"fwd_{h}"].drop_nulls()
            if len(a) < 5 or len(b) < 10:
                continue
            print(f"  [{st}] {h}日: 有圆弧底确认 n={len(a)} 均值={a.mean():+.4f} | "
                  f"无确认 n={len(b)} 均值={b.mean():+.4f} | 差={a.mean()-b.mean():+.4f}")


if __name__ == "__main__":
    main()

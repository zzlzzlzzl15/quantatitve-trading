"""评分卡白名单的 **walk-forward 验证** —— 决定性检验。

## 为什么必须做

现有评分卡 (`signal_scorecard.py`) 的白名单是从**全样本** (2022-2026) 挖出来的:
逐个 (形态 × 级别) 算 t 值, 取 |t| > 2 的。

问题: 用同一段数据既挖白名单又验证白名单 = **选择偏误**。
ML 实验 (`docs/ML_SHAPE_EXPERIMENT.md`) 已经发现:
- 白名单里的 buy 信号在 **2022-2023 年是反着的** (buy_all t = **-3.31**)
- 白名单里的 avoid 信号在 2022-2023 年是**正的** (avoid_all t = **+3.10**)
- 而 2024-2026 年 (占样本 74%) 是正的

所以 "+6.79 的样本外 t" 不能直接采信 —— 它在测试期上被挑选过。

## 本脚本做什么

**真正的 walk-forward**:
- 对每个测试年 Y (2024 / 2025 / 2026):
  1. 只用 **breakout_date < Y-01-01** 的事件作为训练集
  2. 在训练集上按 t 值重新挖一遍白名单 (规则与人工评分卡一致:
     bottom 且 t >= +2 → 买点; top 且 t <= -2 → 回避)
  3. 把**训练窗挖出来的**白名单应用到 Y 年的测试事件上
  4. 报告测试年上 buy 集合 / avoid 集合的 pooled ex 与 t

汇总后给出:
- **逐年 OOS t**: 挖白名单这个"程序"本身有没有样本外价值
- **pooled OOS t**: 三年合并
- 与"用全样本挖的白名单"对比 (带选择偏误的版本)
- 与"等权全市场基准"对比

两种基准都算:
- `size_neutral`: 同市值组等权 (推荐, 消除市值因子暴露)
- `equal_weight`: 全市场等权 (旧口径, 便于与历史结果对照)

用法:
  .venv/bin/python 脚本/形态与突破/walkforward_scorecard.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts" / "patterns"))
from quantlab.patterns.size_neutral import (  # noqa: E402
    SECTOR_PARQUET, add_forward_returns, load_float_shares, _partition_files,
)

FEE = 0.0011 + 0.002
T_THRESHOLD = 2.0
N_SIZE_BUCKETS = 10


def load_sector_events_with_ex(horizons: list[int]) -> pl.DataFrame:
    """板块突破事件 + 两种基准下的超额收益 (size-neutral 与 equal-weight)。"""
    ev = pl.read_parquet(
        ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet")
    ev = ev.with_columns(pl.col("breakout_date").cast(pl.Date))

    # 板块自身的前向收益
    sdf = pl.read_parquet(SECTOR_PARQUET).with_columns(
        pl.col("date").cast(pl.Date)).sort(["thscode", "date"])
    sdf = sdf.with_columns(pl.col("open").shift(-1).over("thscode").alias("next_open"))
    for h in horizons:
        sdf = sdf.with_columns(
            (pl.col("close").shift(-(h + 1)).over("thscode") / pl.col("next_open")
             * (1 - FEE) - 1).alias(f"fwd_{h}"))

    df = ev.join(
        sdf.select(["thscode", "date"] + [f"fwd_{h}" for h in horizons]),
        left_on=["symbol", "breakout_date"], right_on=["thscode", "date"],
        how="inner", suffix="_sx")

    # ── 基准 1: 全市场等权 ──
    eq = sdf.group_by("date").agg([
        pl.col(f"fwd_{h}").mean().alias(f"eq_{h}") for h in horizons])
    df = df.join(eq, left_on="breakout_date", right_on="date", how="left")

    # ── 基准 2: 同市值组等权 ──
    files = _partition_files()
    fs = load_float_shares()
    px = pl.scan_parquet(files).select(
        ["symbol", "date", "open", "close"]).collect()
    px = px.with_columns(pl.col("date").cast(pl.Date))
    px = px.join(fs.select(["symbol", "float_shares"]), on="symbol", how="inner")
    px = px.with_columns((pl.col("close") * pl.col("float_shares") / 1e8).alias("mcap_yi"))
    px = px.filter(pl.col("mcap_yi").is_finite() & (pl.col("mcap_yi") > 0))
    px = px.filter(pl.col("mcap_yi") < 1e6)
    px = px.with_columns(
        (pl.col("mcap_yi").rank("ordinal") / pl.len().over("date") * N_SIZE_BUCKETS)
        .ceil().cast(pl.Int32).clip(1, N_SIZE_BUCKETS).alias("size_bucket"))
    px = add_forward_returns(px, horizons)
    sb = px.group_by(["date", "size_bucket"]).agg([
        pl.col(f"fwd_{h}").mean().alias(f"sb_{h}") for h in horizons])

    cons = pl.read_parquet(ROOT / "data" / "sector_index" / "constituents.parquet")
    cons = cons.rename({"sector": "symbol"})
    mkt = px.select(["symbol", "date", "size_bucket", "mcap_yi"]).with_columns(
        pl.col("symbol").str.replace(r"\..*$", "").alias("ticker"))
    med = (cons.join(mkt, left_on="ticker", right_on="ticker", how="inner")
           .group_by(["symbol", "date"])
           .agg([pl.col("size_bucket").median().alias("size_bucket"),
                 pl.col("mcap_yi").median().alias("mcap_yi")]))
    med = med.with_columns(
        pl.col("size_bucket").round(0).cast(pl.Int32)
        .clip(1, N_SIZE_BUCKETS).alias("size_bucket"))

    df = (df.join(med, left_on=["symbol", "breakout_date"],
                  right_on=["symbol", "date"], how="inner", suffix="_sz")
          .join(sb, left_on=["breakout_date", "size_bucket"],
                right_on=["date", "size_bucket"], how="left"))

    for h in horizons:
        df = df.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"eq_{h}")).alias(f"eqex_{h}"))
        df = df.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"sb_{h}")).alias(f"sex_{h}"))
    return df


def t_stat(s: pl.Series) -> tuple[float, float, int]:
    s = s.drop_nulls()
    n = len(s)
    if n < 5 or s.std() == 0:
        return (s.mean() if n else 0.0, 0.0, n)
    return s.mean(), s.mean() / (s.std() / n ** 0.5), n


def mine_white_list(train: pl.DataFrame, ex_col: str) -> tuple[set, set]:
    """在训练集上按 t 值挖白名单 (规则与人工评分卡一致)。"""
    buy, avoid = set(), set()
    for key, sub in train.group_by(["direction", "pattern", "scale"], maintain_order=True):
        direction, pattern, scale = (key if isinstance(key, (list, tuple)) else (key,))
        _, t, n = t_stat(sub[ex_col])
        if n < 30:
            continue
        if direction == "bottom" and t >= T_THRESHOLD:
            buy.add((pattern, scale))
        elif direction == "top" and t <= -T_THRESHOLD:
            avoid.add((pattern, scale))
    return buy, avoid


def _with_key(events: pl.DataFrame) -> pl.DataFrame:
    """加上 '形态|级别' 组合键列, 便于用 is_in 高效筛选。"""
    if "pkey" in events.columns:
        return events
    return events.with_columns(
        (pl.col("pattern") + "|" + pl.col("scale")).alias("pkey"))


def eval_set(events: pl.DataFrame, keys: set, ex_col: str) -> tuple[float, float, int]:
    if not keys:
        return (0.0, 0.0, 0)
    kset = {f"{p}|{s}" for p, s in keys}
    sub = events.filter(pl.col("pkey").is_in(kset))
    return t_stat(sub[ex_col])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="10,20")
    ap.add_argument("--test-years", default="2024,2025,2026")
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]
    test_years = [int(x) for x in args.test_years.split(",")]

    print("加载板块事件 + 两套基准 ...", flush=True)
    df = _with_key(load_sector_events_with_ex(horizons))
    print(f"可检验事件: {df.height} 条, "
          f"{df['breakout_date'].min()} ~ {df['breakout_date'].max()}\n")

    h = 10   # 主口径: 持有 10 日 (与评分卡一致)
    ex_col = f"sex_{h}"       # size-neutral
    ex_eq = f"eqex_{h}"      # equal-weight

    print("=" * 78)
    print(f"评分卡白名单的 walk-forward 验证 (目标: ex_{h}, 市值中性化基准)")
    print("=" * 78)

    all_rows = []
    for y in test_years:
        cutoff = pl.date(y, 1, 1)
        train = df.filter(pl.col("breakout_date") < cutoff)
        test = df.filter((pl.col("breakout_date") >= cutoff)
                        & (pl.col("breakout_date") < pl.date(y + 1, 1, 1)))
        if train.height < 200 or test.height < 50:
            print(f"\n[{y}] 样本不足, 跳过 (train={train.height}, test={test.height})")
            continue
        buy, avoid = mine_white_list(train, ex_col)
        print(f"\n──── 测试年 {y} ────  训练集 {train.height} 条, 测试集 {test.height} 条")
        print(f"  训练窗挖出的白名单: 买点 {len(buy)} 个, 回避 {len(avoid)} 个")
        for k in sorted(buy):
            print(f"    买 {k[0]:<22s} {k[1]}")
        for k in sorted(avoid):
            print(f"    避 {k[0]:<22s} {k[1]}")

        for ex, label in ((ex_col, "size-neutral"), (ex_eq, "equal-weight")):
            b_ex, b_t, b_n = eval_set(test, buy, ex)
            a_ex, a_t, a_n = eval_set(test, avoid, ex)
            print(f"  [{label:<13s}] buy: ex={b_ex * 100:+.3f}% t={b_t:+.2f} (n={b_n})   "
                  f"avoid: ex={a_ex * 100:+.3f}% t={a_t:+.2f} (n={a_n})")
            all_rows.append({"test_year": y, "benchmark": label,
                             "buy_ex": b_ex, "buy_t": b_t, "buy_n": b_n,
                             "avoid_ex": a_ex, "avoid_t": a_t, "avoid_n": a_n,
                             "n_train": train.height, "n_test": test.height,
                             "buy_set": ";".join(f"{p}|{s}" for p, s in sorted(buy)),
                             "avoid_set": ";".join(f"{p}|{s}" for p, s in sorted(avoid))})

    if not all_rows:
        raise SystemExit("没有可评估的折")

    out = pl.DataFrame(all_rows)
    print("\n" + "=" * 78)
    print("汇总 (walk-forward: 白名单只在训练窗内挖, 测试年从未参与挑选)")
    print("=" * 78)
    for bench in out["benchmark"].unique().sort().to_list():
        b = out.filter(pl.col("benchmark") == bench)
        # pooled: 把各折的事件合起来算
        buy_ex, buy_t, buy_n = 0.0, 0.0, 0
        avoid_ex, avoid_t, avoid_n = 0.0, 0.0, 0
        for r in b.iter_rows(named=True):
            for label, acc in (("buy", "buy"), ("avoid", "avoid")):
                keys = set()
                raw = r[f"{acc}_set"]
                if raw:
                    keys = {tuple(k.split("|")) for k in raw.split(";")}
                sub = df.filter(
                    (pl.col("breakout_date") >= pl.date(r["test_year"], 1, 1))
                    & (pl.col("breakout_date") < pl.date(r["test_year"] + 1, 1, 1))
                    & (pl.col("pkey").is_in({f"{p}|{s}" for p, s in keys})
                       if keys else pl.lit(False)))
                col = ex_col if bench == "size-neutral" else ex_eq
                m, t, n = t_stat(sub[col])
                if label == "buy":
                    buy_ex += m * n; buy_n += n
                else:
                    avoid_ex += m * n; avoid_n += n
        buy_ex = buy_ex / max(buy_n, 1)
        avoid_ex = avoid_ex / max(avoid_n, 1)
        print(f"\n[{bench}]")
        print(f"  buy   pooled: ex={buy_ex * 100:+.3f}%  n={buy_n}  (逐年 t: "
              f"{', '.join(f'{x:+.2f}' for x in b['buy_t'].to_list())})")
        print(f"  avoid pooled: ex={avoid_ex * 100:+.3f}%  n={avoid_n}  (逐年 t: "
              f"{', '.join(f'{x:+.2f}' for x in b['avoid_t'].to_list())})")

    out_path = ROOT / "reports" / "pattern_events" / "walkforward_scorecard.parquet"
    out.write_parquet(out_path)
    print(f"\n已保存 {out_path}")


if __name__ == "__main__":
    main()

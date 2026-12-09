"""abu 借鉴实验 —— 时间序列 z-score vs 横截面分位。

## abu 做了什么 (读源码得到的事实)

`abupy/TLineBu/ABuTLine.py` 的 `score` 属性:

    score = (close - low) / (high - low)
    其中 high = mean + std, low = mean - std
    ⟹ score = 0.5 + z/2     (z = (close - mean) / std)

`abupy/TradeBu/ABuMLFeature.py::AbuFeatureWave.calc_feature`:
- 取**突破日之前一整年**的收盘序列 (wave_wide = g_market_trade_year)
- 对 3 个窗口 (xd = 42 / 84 / 126 日) 各算一次滚动 std
- 每条技术线取当前的 `score` → `buy_wave_score1/2/3`

`abupy/TLineBu/ABuTLWave.py::calc_wave_weight_abs`:
- 先 `demean` (减均值), 再 `(demean ** 2) * sign(demean)` 放大极端值, 再 EWM 平滑

## 关键差异

| | 本项目现状 | abu |
|---|---|---|
| 标准化方式 | **横截面分位** (当天所有形态事件里排第几) | **时间序列 z-score** (对自身 1 年历史) |
| 尺度 | 单一 | 多尺度 (42/84/126) |
| 依赖 | 依赖**当天有多少个事件** ← 缺陷 | 每个标的独立可算 |

横截面分位的缺陷: 若某天只有 3 个事件, 分位就是 1/3, 2/3, 3/3 —— 极粗糙。
时间序列 z-score 完全不受当天事件数影响。

## 本脚本检验什么

对**未来波动率** (已验证稳定的目标) 比较三种分数:
1. `xs_composite`  —— 本项目现状: 四个形态几何特征的当日横截面分位均值
2. `ts_wave`       —— abu 式: 突破日波动率对自身 1 年历史的 z-score (多尺度均值)
3. `ts_wave_amp`   —— abu 式 + `(z**2)*sign(z)` 放大极端值
4. `combined`      —— 两者之和 (横截面形态几何 + 时间序列波动)

逐年 Spearman IC, 目标是**未来 10 日波动率**。
同时报告每个分数的**符号稳定性** (多少年同号) 与 IC 幅度。

## 统计纪律

- 所有特征都是突破日当时可知的点时量 (只用 `<= breakout_date` 的数据)。
- 逐年独立计算 IC, 报告符号一致性而非单年显著性。
- n < 50 的格子标注不可信。

用法:
  .venv/bin/python 脚本/形态与突破/wave_zscore.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

from quantlab.patterns.walkforward_scorecard import load_sector_events_with_ex  # noqa: E402
from quantlab.patterns.shape_score_probe import spearman  # noqa: E402

# abu 的三个波动窗口 (ABuMLFeature: xd = wave_xd * (1,2,3), wave_xd 默认 42)
ABU_WAVE_WINDOWS = (42, 84, 126)
# abu 取突破日之前一整年
ABU_LOOKBACK = 252
VOL_WINDOW = 10


def add_ts_wave(sectors: pl.DataFrame) -> pl.DataFrame:
    """给板块日线加 abu 式的时间序列波动 z-score。

    严格只用 `<= 当日` 的数据 (rolling + 自身), 无未来信息。
    """
    df = sectors.sort(["symbol", "date"]).with_columns(
        pl.col("close").pct_change().over("symbol").alias("ret"))
    for w in ABU_WAVE_WINDOWS:
        # 滚动 std (窗口 w), 再对自身 1 年历史做 z-score
        df = df.with_columns(
            pl.col("ret").rolling_std(window_size=w).over("symbol").alias(f"sd{w}"))
        df = df.with_columns([
            pl.col(f"sd{w}").rolling_mean(window_size=ABU_LOOKBACK).over("symbol")
            .alias(f"sd{w}_mean"),
            pl.col(f"sd{w}").rolling_std(window_size=ABU_LOOKBACK).over("symbol")
            .alias(f"sd{w}_std"),
        ])
        # score = 0.5 + z/2  (abu 的定义)
        df = df.with_columns(
            ((pl.col(f"sd{w}") - pl.col(f"sd{w}_mean")) / pl.col(f"sd{w}_std")
             * 0.5 + 0.5).alias(f"ts{w}"))
    return df


def main() -> None:
    ev = load_sector_events_with_ex([VOL_WINDOW])
    ev = ev.with_columns(pl.col("breakout_date").dt.year().alias("year"))

    sectors = pl.read_parquet(ROOT / "data" / "sector_index" / "daily.parquet")
    sectors = sectors.rename({"thscode": "symbol"}).with_columns(
        pl.col("date").cast(pl.Date))
    sw = add_ts_wave(sectors)

    # 未来波动率 (标签)
    sw = sw.with_columns(
        pl.col("ret").rolling_std(window_size=VOL_WINDOW).shift(-VOL_WINDOW)
        .over("symbol").alias("fwd_vol"))

    cols = ["symbol", "date", "fwd_vol"] + [f"ts{w}" for w in ABU_WAVE_WINDOWS]
    ev = ev.join(sw.select(cols), left_on=["symbol", "breakout_date"],
                 right_on=["symbol", "date"], how="inner")

    # ── 构造四个候选分数 ──
    ev = ev.with_columns(
        pl.concat_list([f"ts{w}" for w in ABU_WAVE_WINDOWS]).list.mean().alias("ts_wave"))
    # abu 的 (z**2)*sign(z) 放大: z = (score - 0.5) * 2
    ev = ev.with_columns(
        pl.concat_list([((pl.col(f"ts{w}") - 0.5) * 2) ** 2
                        * (((pl.col(f"ts{w}") - 0.5) * 2).sign())
                        for w in ABU_WAVE_WINDOWS]).list.mean().alias("ts_wave_amp"))

    # 本项目现状: 横截面形态几何分位
    from quantlab.patterns.shape_score import add_shape_scores
    ev = add_shape_scores(ev)
    ev = ev.with_columns((pl.col("shape_score") / 100.0).alias("xs_composite"))

    # 合并: 两者都转成横截面分位后再相加 (量纲统一)
    ev = ev.with_columns([
        (pl.col("xs_composite").rank("ordinal").over("breakout_date")
         / pl.len().over("breakout_date")).alias("r_xs"),
        (pl.col("ts_wave").rank("ordinal").over("breakout_date")
         / pl.len().over("breakout_date")).alias("r_ts"),
    ])
    ev = ev.with_columns(
        ((pl.col("r_xs") + pl.col("r_ts")) / 2).alias("combined"))

    years = sorted(ev["year"].unique().to_list())
    scores = ["xs_composite", "ts_wave", "ts_wave_amp", "combined"]

    print(f"事件: {ev.height} 条\n")
    for direction in ("bottom", "top"):
        sub = ev.filter(pl.col("direction") == direction)
        if sub.height < 200:
            continue
        print("=" * 100)
        print(f"方向 {direction} —— 分数 vs **未来 {VOL_WINDOW} 日波动率** 的逐年 Spearman IC")
        print("=" * 100)
        print(f"{'分数':<16}" + "".join(f"{y:>10}" for y in years)
              + f"{'IC均值':>10}{'同号年':>9}  判定")
        for sc in scores:
            ics = []
            for y in years:
                sy = sub.filter(pl.col("year") == y)
                if sy.height < 50:
                    ics.append(float("nan"))
                    continue
                ic = spearman(sy[sc], sy["fwd_vol"])
                ics.append(ic)
            nz = [x for x in ics if x == x]
            if not nz:
                continue
            pos = sum(1 for x in nz if x > 0)
            stable = len(set(1 if x > 0 else -1 for x in nz)) <= 1
            cells = "".join(f"{x:>10.3f}" if x == x else f"{'n/a':>10}" for x in ics)
            print(f"{sc:<16}{cells}{sum(nz) / len(nz):>10.3f}"
                  f"{max(pos, len(nz) - pos)}/{len(nz):>7}  "
                  f"{'✅稳定' if stable else '❌翻号'}")
        print()

    # ── 汇总表 ──
    print("=" * 100)
    print("汇总: 各分数预测未来波动率的稳定性 (两方向合并看)")
    print("=" * 100)
    print(f"{'分数':<16}{'方向':<9}{'IC均值':>10}{'最小|IC|':>11}{'同号年':>9}  判定")
    for direction in ("bottom", "top"):
        sub = ev.filter(pl.col("direction") == direction)
        for sc in scores:
            ics = []
            for y in years:
                sy = sub.filter(pl.col("year") == y)
                if sy.height < 50:
                    continue
                ic = spearman(sy[sc], sy["fwd_vol"])
                if ic == ic:
                    ics.append(ic)
            if not ics:
                continue
            pos = sum(1 for x in ics if x > 0)
            stable = len(set(1 if x > 0 else -1 for x in ics)) <= 1
            print(f"{sc:<16}{direction:<9}{sum(ics) / len(ics):>10.3f}"
                  f"{min(abs(x) for x in ics):>11.3f}"
                  f"{max(pos, len(ics) - pos)}/{len(ics):>7}  "
                  f"{'✅稳定' if stable else '❌翻号'}")

    out = ROOT / "reports" / "pattern_events" / "wave_zscore.parquet"
    ev.select(["symbol", "breakout_date", "year", "direction", "pattern", "scale",
               "fwd_vol", "xs_composite", "ts_wave", "ts_wave_amp", "combined"]
              ).write_parquet(out)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

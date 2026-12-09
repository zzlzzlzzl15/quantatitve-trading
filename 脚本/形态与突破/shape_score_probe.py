"""连续形态分数的稳健性检验 —— 「打分控仓」路线的前置验证。

## 动机

评分卡的白名单是**分类**的: 某个 (形态, 级别) 要么买要么不买。
问题 (见 scorecard_robustness.py):
- 17 个组合里只有 1 个符号逐年稳定
- 逐组合 t 值的选择偏误让 walk-forward 回测从 +21.19% 掉到 -9.27%

替代路线: 不按组合挑, 而是给每个形态事件打一个**连续分数**, 用分数决定仓位。
连续分数把信息聚合起来, 理论上比"挑几个类别"更稳 —— 但**必须验证**。

## 本脚本检验什么

对每个候选分数, 分方向 (bottom/top) 逐年计算:
1. **IC**: 分数与 10 日超额收益的 Spearman 秩相关 (是否单调)
2. **分位单调性**: 分数五分位各自的平均超额 (高分位是否更好)
3. **符号稳定性**: IC 在各年是否同号

分数候选 (全部是**突破日当时可知**的点时特征, 无未来信息):
- `formed_quality`: 形态引擎算出的成形质量 (0~1)
- `volume_ratio`: 突破日相对均量的放量倍数
- `height_pct`: 颈线高度 / 价格
- `volume_confirmed`: 是否放量确认 (0/1)
- `composite`: 上述四者的横截面分位均值

用法:
  .venv/bin/python 脚本/形态与突破/shape_score_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

from quantlab.patterns.walkforward_scorecard import load_sector_events_with_ex, t_stat  # noqa: E402

SCORE_COLS = ["formed_quality", "volume_ratio", "height_pct", "volume_confirmed"]


def add_scores(df: pl.DataFrame) -> pl.DataFrame:
    """给每个候选分数加横截面分位 (每日内 rank), 消除市场整体漂移。"""
    df = df.with_columns(
        (pl.col("volume_confirmed").cast(pl.Float64)).alias("volume_confirmed"))
    for c in SCORE_COLS:
        df = df.with_columns(
            (pl.col(c).rank("ordinal").over("breakout_date")
             / pl.len().over("breakout_date")).alias(f"p_{c}"))
    pcols = [f"p_{c}" for c in SCORE_COLS]
    df = df.with_columns(
        pl.concat_list(pcols).list.mean().alias("p_composite"))
    return df


def spearman(x: pl.Series, y: pl.Series) -> float:
    """无 scipy 依赖的 Spearman 秩相关。"""
    d = pl.DataFrame({"x": x, "y": y}).drop_nulls()
    if d.height < 30:
        return float("nan")
    rx = d["x"].rank("ordinal").to_numpy()
    ry = d["y"].rank("ordinal").to_numpy()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (rx ** 2).sum() ** 0.5 * (ry ** 2).sum() ** 0.5
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def quintile_table(df: pl.DataFrame, score_col: str, ex_col: str) -> list[float]:
    """分数五分位 → 各分位平均超额 (从小到大)。"""
    d = df.filter(pl.col(score_col).is_not_null() & pl.col(ex_col).is_not_null())
    if d.height < 100:
        return []
    d = d.with_columns(
        pl.col(score_col).rank("ordinal").over("breakout_date")
        .truediv(pl.len().over("breakout_date"))
        .mul(5).ceil().clip(1, 5).cast(pl.Int32).alias("q"))
    return [float(d.filter(pl.col("q") == q)[ex_col].mean())
            for q in range(1, 6)]


def main() -> None:
    horizons = [10]
    df = load_sector_events_with_ex(horizons)
    df = df.with_columns(pl.col("breakout_date").dt.year().alias("year"))
    df = add_scores(df)
    years = sorted(df["year"].unique().to_list())
    ex_col = "sex_10"

    print(f"事件: {df.height} 条\n")
    for direction in ("bottom", "top"):
        sub_all = df.filter(pl.col("direction") == direction)
        if sub_all.height < 200:
            continue
        print("=" * 104)
        print(f"{'方向':<8}候选分数 —— 逐年 Spearman IC (分数 vs 10日市值中性超额) 与五分位均值超额")
        print("=" * 104)
        for score in ["formed_quality", "volume_ratio", "height_pct",
                      "volume_confirmed", "composite"]:
            pcol = f"p_{score}"
            ics, print_rows = [], []
            for y in years:
                sy = sub_all.filter(pl.col("year") == y)
                if sy.height < 100:
                    ics.append(float("nan"))
                    continue
                ic = spearman(sy[pcol], sy[ex_col])
                ics.append(ic)
                q = quintile_table(sy, pcol, ex_col)
                print_rows.append((y, sy.height, ic, q))
            nz = [x for x in ics if x == x]
            stable = len(set(1 if x > 0 else -1 for x in nz)) <= 1 if nz else False
            print(f"\n── {score} {'  ✅ 符号稳定' if stable else '  ❌ 翻号'}")
            print(f"{'年':<8}{'n':>7}{'IC':>9}   " + "".join(f"{'Q'+str(i+1):>10}" for i in range(5)))
            for y, n, ic, q in print_rows:
                ic_s = f"{ic:>9.3f}" if ic == ic else "      n/a"
                qs = "".join(f"{v * 100:>9.2f}%" if v is not None else "       n/a"
                             for v in q) if q else "".join("       n/a" for _ in range(5))
                print(f"{y:<8}{n:>7}{ic_s}   {qs}")
        print()

    # ── 综合: 所有候选分数的稳定性排名 ──
    print("=" * 104)
    print("汇总: 各候选分数的逐年 IC 一致性 (方向分开统计)")
    print("=" * 104)
    print(f"{'分数':<20}{'方向':<9}{'IC均值':>9}{'IC最小|值|':>12}{'同号年数':>10}{'判定':>10}")
    for direction in ("bottom", "top"):
        sub_all = df.filter(pl.col("direction") == direction)
        for score in ["formed_quality", "volume_ratio", "height_pct",
                      "volume_confirmed", "composite"]:
            pcol = f"p_{score}"
            ics = []
            for y in years:
                sy = sub_all.filter(pl.col("year") == y)
                if sy.height < 100:
                    continue
                ic = spearman(sy[pcol], sy[ex_col])
                if ic == ic:
                    ics.append(ic)
            if not ics:
                continue
            signs = [1 if x > 0 else -1 for x in ics]
            stable = len(set(signs)) <= 1
            mean_ic = sum(ics) / len(ics)
            print(f"{score:<20}{direction:<9}{mean_ic:>9.3f}"
                  f"{min(abs(x) for x in ics):>12.3f}"
                  f"{sum(1 for s in signs if s > 0) if signs[0] > 0 else sum(1 for s in signs if s < 0):>10}"
                  f"{'✅稳定' if stable else '❌翻号':>10}")


if __name__ == "__main__":
    main()

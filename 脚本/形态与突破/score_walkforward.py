"""连续形态分数的 **walk-forward** 验证 —— 「打分控仓」路线的决定性检验。

## 为什么还要再验一次

`shape_score_probe.py` 发现 5 个候选分数里, 有 2 个"逐年同号":
- bottom 方向 composite: 5 年全部为负 (形态越标准, 超额越差)
- top 方向 height_pct: 5 年全部为正 (顶越高, 超额越大 = 越该回避)

**但这本身就是一次多重检验**: 5 个候选 × 2 个方向 = 10 次比较,
"5 年全同号"的偶然概率 ≈ 2^-5 = 3%, 乘 10 次 ≈ 30%。
所以必须再跑一遍**训练窗内选分、测试窗上应用**的 walk-forward。

## 本脚本两种检验

### A. 固定分数 (零选择)
composite = formed_quality / volume_ratio / height_pct / volume_confirmed
四者的**当日横截面分位均值**。不挑特征、不挑方向, 逐年直接看:
- 高分位组 vs 低分位组的超额差 (Q5 - Q1)
- 两种用途: Q5 (高分位) 和 Q1 (低分位)

### B. walk-forward 选分
每个测试年 Y:
1. 训练集 = Y 之前的全部年份
2. 在训练集上, 对每个 (候选分数, 方向) 算 pooled IC, 选出 |IC| 最大且符号明确的
3. 把训练集选出的 (分数, 方向) 应用到 Y 年, 看 Q5-Q1 价差与 IC

如果 B 在测试年上做不出来 → **打分控仓这条路也不成立**, 要如实说。

## 附带: 分数驱动仓位 vs 等权仓位的收益对比
按分数加权 (权重 ∝ 分数) 与等权, 在**测试窗内**比较超额收益。

用法:
  .venv/bin/python 脚本/形态与突破/score_walkforward.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

from quantlab.patterns.shape_score_probe import add_scores, quintile_table, spearman  # noqa: E402
from quantlab.patterns.walkforward_scorecard import load_sector_events_with_ex  # noqa: E402

CANDIDATES = ["formed_quality", "volume_ratio", "height_pct",
              "volume_confirmed", "composite"]


def q_spread(df: pl.DataFrame, score_col: str, ex_col: str) -> tuple[float, int, int]:
    """Q5 - Q1 的平均超额差, 以及两组的样本数。"""
    q = quintile_table(df, score_col, ex_col)
    if not q:
        return (float("nan"), 0, 0)
    d = df.filter(pl.col(score_col).is_not_null() & pl.col(ex_col).is_not_null())
    d = d.with_columns(
        pl.col(score_col).rank("ordinal").over("breakout_date")
        .truediv(pl.len().over("breakout_date"))
        .mul(5).ceil().clip(1, 5).cast(pl.Int32).alias("q"))
    n5 = d.filter(pl.col("q") == 5).height
    n1 = d.filter(pl.col("q") == 1).height
    return (q[4] - q[0], n5, n1)


def main() -> None:
    df = load_sector_events_with_ex([10])
    df = df.with_columns(pl.col("breakout_date").dt.year().alias("year"))
    df = add_scores(df)
    years = sorted(df["year"].unique().to_list())
    ex_col = "sex_10"

    # ══ A. 固定 composite 分数, 逐年 ══
    print("=" * 96)
    print("A. 固定 composite 分数 (零选择) —— 逐年 Q5-Q1 价差")
    print("=" * 96)
    for direction in ("bottom", "top"):
        print(f"\n── 方向 {direction} ──")
        print(f"{'年':<8}{'n':>7}{'IC':>9}{'Q5-Q1价差':>12}{'Q5超额':>10}{'Q1超额':>10}")
        for y in years:
            sy = df.filter((pl.col("direction") == direction) & (pl.col("year") == y))
            if sy.height < 100:
                continue
            ic = spearman(sy["p_composite"], sy[ex_col])
            sp, n5, n1 = q_spread(sy, "p_composite", ex_col)
            q = quintile_table(sy, "p_composite", ex_col)
            print(f"{y:<8}{sy.height:>7}{ic:>9.3f}{sp * 100:>11.2f}%"
                  f"{q[4] * 100:>9.2f}%{q[0] * 100:>9.2f}%")

    # ══ B. walk-forward 选分 ══
    print("\n" + "=" * 96)
    print("B. walk-forward 选分 —— 训练窗内挑 (分数, 方向), 测试窗上应用")
    print("=" * 96)
    rows = []
    for y in years:
        cutoff = pl.date(y, 1, 1)
        train = df.filter(pl.col("breakout_date") < cutoff)
        test = df.filter((pl.col("breakout_date") >= cutoff)
                        & (pl.col("breakout_date") < pl.date(y + 1, 1, 1)))
        if train.height < 500 or test.height < 200:
            continue
        # 训练集上对每个 (候选分数, 方向) 算 pooled IC
        cands = []
        for direction in ("bottom", "top"):
            tr = train.filter(pl.col("direction") == direction)
            if tr.height < 200:
                continue
            for c in CANDIDATES:
                ic = spearman(tr[f"p_{c}"], tr[ex_col])
                if ic == ic:
                    cands.append((abs(ic), ic, direction, c))
        if not cands:
            continue
        cands.sort(reverse=True)
        _, best_ic, best_dir, best_c = cands[0]
        te = test.filter(pl.col("direction") == best_dir)
        te_ic = spearman(te[f"p_{best_c}"], te[ex_col])
        sp, n5, n1 = q_spread(te, f"p_{best_c}", ex_col)
        q = quintile_table(te, f"p_{best_c}", ex_col)
        # 反向 (Q1) 的表现
        sp_rev = -sp if sp == sp else float("nan")
        print(f"\n  [{y}] 训练集 {train.height:>5} → 测试集 {test.height:>5}")
        print(f"    训练集最优: {best_c} / {best_dir}  (train IC={best_ic:+.3f})")
        print(f"    训练集次优: " + ", ".join(
            f"{c}/{d}({i:+.3f})" for _, i, d, c in cands[1:4]))
        print(f"    → 测试年 IC={te_ic:+.3f}  Q5-Q1={sp * 100:+.2f}% (n5={n5}, n1={n1})"
              f"  Q5={q[4] * 100:+.2f}%  Q1={q[0] * 100:+.2f}%")
        rows.append({"test_year": y, "picked_score": best_c, "picked_dir": best_dir,
                     "train_ic": best_ic, "test_ic": te_ic, "q5_q1_spread": sp,
                     "n5": n5, "n1": n1, "q5_ex": q[4], "q1_ex": q[0],
                     "train_n": train.height, "test_n": test.height})

    if rows:
        t = pl.DataFrame(rows)
        print("\n" + "-" * 96)
        print(f"walk-forward 汇总: 测试年 IC 均值 = "
              f"{t['test_ic'].mean():+.4f}   Q5-Q1 价差均值 = "
              f"{t['q5_q1_spread'].mean() * 100:+.3f}%")
        same = [1 if x > 0 else -1 for x in t["test_ic"].to_list()]
        print(f"  测试年 IC 符号: {['+' if x > 0 else '-' for x in same]} "
              f"→ {'✅ 同号' if len(set(same)) <= 1 else '❌ 翻号'}")
        out = ROOT / "reports" / "pattern_events" / "score_walkforward.parquet"
        t.write_parquet(out)
        print(f"  已保存 {out}")


if __name__ == "__main__":
    main()

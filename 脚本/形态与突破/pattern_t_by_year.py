"""逐 (形态 × 级别 × 年) 的 t 值矩阵 —— 检验「关系翻号」假设。

## 背景

ML 实验 (`docs/ML_SHAPE_EXPERIMENT.md`) 发现: 评分卡里的 buy 信号在 2022-2023 年
是**反着的** (buy_all t = -3.31), 在 2024-2026 年是正的 (+6.79)。
但 2024-2026 占样本的 74%, 且白名单本身是从全样本挖的 —— 所以 "+6.79" 有选择偏误。

本脚本把每个 (形态, 级别) 组合按**年**拆开, 直接看 t 值矩阵:
- 如果某个组合在某些年是 +4、某些年是 -4 → **关系会翻号**, 该组合的"有效性"
  是特定市场状态的产物, 不是稳定的形态 alpha。
- 如果所有年同号 → 才是真 alpha。

输出:
  reports/pattern_events/pattern_t_by_year.parquet   (长表: year, pattern, scale, ...)
  reports/pattern_events/pattern_t_matrix.csv         (宽表, 便于人读)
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


def main() -> None:
    horizons = [10, 20]
    df = load_sector_events_with_ex(horizons)
    df = df.with_columns(pl.col("breakout_date").dt.year().alias("year"))
    print(f"事件: {df.height} 条, 年份 {df['year'].min()}~{df['year'].max()}\n")

    rows = []
    for (year, direction, pattern, scale), sub in df.group_by(
            ["year", "direction", "pattern", "scale"], maintain_order=True):
        y, d, p, s = (year if isinstance(year, int) else year[0],
                      direction if isinstance(direction, str) else direction[0],
                      pattern if isinstance(pattern, str) else pattern[0],
                      scale if isinstance(scale, str) else scale[0])
        row = {"year": y, "direction": d, "pattern": p, "scale": s,
               "n": sub.height}
        for h in horizons:
            for pre, col in (("sn", f"sex_{h}"), ("eq", f"eqex_{h}")):
                m, t, n = t_stat(sub[col])
                row[f"{pre}ex{h}"] = m
                row[f"{pre}t{h}"] = t
                row[f"{pre}n{h}"] = n
        rows.append(row)

    out = pl.DataFrame(rows).sort(["pattern", "scale", "year"])
    out_path = ROOT / "reports" / "pattern_events" / "pattern_t_by_year.parquet"
    out.write_parquet(out_path)

    # 人读的矩阵 (size-neutral)
    for h in (10, 20):
        years = sorted(out["year"].unique().to_list())
        print("=" * 96)
        print(f"逐 (形态 × 级别) 的 t 值矩阵 —— **市值中性化**基准, 持有 {h} 日")
        print("=" * 96)
        print(f"{'方向':<7}{'形态':<24}{'级别':<8}"
              + "".join(f"{y:>9}" for y in years) + "   翻号?")
        for (d, p_, s_), grp in out.group_by(["direction", "pattern", "scale"],
                                             maintain_order=True):
            g = {int(r["year"]): (r.get(f"snt{h}"), r.get(f"snn{h}"))
                 for r in grp.iter_rows(named=True)}
            cells, signs = [], []
            for y in years:
                if y not in g:
                    cells.append("      - ")
                    continue
                t, n = g[y]
                if t is None or (n or 0) < 30:
                    cells.append("     n/a")
                    signs.append(0)
                    continue
                cells.append(f"{t:>8.2f} ")
                signs.append(1 if t > 0 else -1)
            nz = [x for x in signs if x != 0]
            flip = "★翻号" if len(set(nz)) > 1 else ""
            print(f"{d:<7}{p_:<24}{s_:<8}" + "".join(cells) + f"   {flip}")
        print()

    print(f"已保存 {out_path}")


if __name__ == "__main__":
    main()

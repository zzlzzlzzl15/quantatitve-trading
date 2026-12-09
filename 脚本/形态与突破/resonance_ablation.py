"""共振策略消融验证 —— 三层共振是否真的比单层强?

## 五组对照

| 组 | 大盘 | 板块 | 个股 | 检验什么 |
|---|:-:|:-:|:-:|---|
| A | ✗ | ✓ | ✗ | 板块单独 (基线) |
| B | ✓ | ✓ | ✗ | 加大盘是否提升 |
| C | ✗ | ✓ | ✓ | 加个股是否提升 |
| **D** | ✓ | ✓ | ✓ | **三层共振** |
| E | ✗ | ✗ | ✓ | 个股单独 (已知负 alpha) |

## 关键统计纪律

1. **样本不独立**: 一只股票平均属于 14.5 个板块, 同一突破事件被多个板块
   重复计数。所以 t 值必须按 **(板块, 日期)** 聚合后再算, 不能按个股。
2. **W 不能挑**: W ∈ {0,3,5,10,20} 全部报告, 最终取值必须 walk-forward 定。
3. **逐年一致性 > t 值**: 组合级 t 值逐年会翻号, 必须看逐年为正的比例。
4. **基准**: 用板块自身收益 (绝对), 另算相对全市场等权的超额。
"""
from __future__ import annotations
import sys

import argparse
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
EVENTS = ROOT / "reports/pattern_events/resonance_events.parquet"

HORIZON = 10


def t_stat(s: pl.Series) -> float:
    v = s.drop_nulls()
    if len(v) < 10 or not v.std():
        return 0.0
    return float(v.mean() / (v.std() / len(v) ** 0.5))


def summarize(df: pl.DataFrame, label: str) -> dict:
    ex = df[f"fwd_{HORIZON}"].drop_nulls()
    if len(ex) < 10:
        return {"label": label, "n": len(ex)}
    years = df.with_columns(pl.col("sector_date").cast(pl.Utf8).str.slice(0, 4).alias("y"))
    pos = 0
    tot = 0
    for r in years.group_by("y").agg(pl.col(f"fwd_{HORIZON}").mean().alias("m")).iter_rows(named=True):
        if r["m"] is None:
            continue
        tot += 1
        if r["m"] > 0:
            pos += 1
    return {
        "label": label, "n": len(ex),
        "mean": float(ex.mean()), "t": t_stat(ex),
        "win": float((ex > 0).mean()), "pos_years": f"{pos}/{tot}",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="0,5")
    args = ap.parse_args()
    windows = [int(x) for x in args.windows.split(",") if x.strip()]

    ev = pl.read_parquet(EVENTS)
    print("=== 共振策略消融验证 (板块自身 H=10 前瞻收益) ===\n")

    for W in windows:
        d = ev.filter(pl.col("W") == W)
        print(f"── W = {W} 天 ──")
        print("%-34s %7s %10s %8s %8s %8s" % ("组", "事件数", "平均收益", "t值", "胜率", "逐年为正"))
        groups = [
            ("A 板块单独 (无大盘/个股)", d),
            ("B 板块+大盘 (无个股)", d.filter(pl.col("idx_hit"))),
            ("C 板块+个股 (无大盘)", d.filter(pl.col("n_stock") >= 1)),
            ("D 三层共振 (大盘+板块+个股)", d.filter(pl.col("idx_hit") & (pl.col("n_stock") >= 1))),
            ("D+ 强共振 (个股≥3只)", d.filter(pl.col("idx_hit") & (pl.col("n_stock") >= 3))),
            ("E 无大盘无个股要求(全部)", d),
        ]
        for label, g in groups:
            r = summarize(g, label)
            if r.get("n", 0) < 10:
                print("%-34s %7d %10s" % (label, r.get("n", 0), "(样本不足)"))
                continue
            print("%-34s %7d %+9.3f%% %+8.2f %7.1f%% %8s" % (
                label, r["n"], r["mean"] * 100, r["t"], r["win"] * 100, r["pos_years"]))
        print()

        # 级别单调性
        print("  级别单调性 (L0 < L1 < L2 < L3 ?):")
        for lv in ("L0", "L1", "L2", "L3"):
            g = d.filter(pl.col("level") == lv)
            r = summarize(g, lv)
            if r.get("n", 0) >= 10:
                print("    %-4s n=%-6d 平均 %+7.3f%%  t=%+6.2f  逐年 %s" % (
                    lv, r["n"], r["mean"] * 100, r["t"], r["pos_years"]))
        print()

        # 个股突破个数的单调性 —— 用户核心直觉: "好几个个股均处于突破时确定性最强"
        print("  个股突破个数 (大盘同期) 的单调性:")
        for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 999)):
            g = d.filter(pl.col("idx_hit") & (pl.col("n_stock") >= lo) & (pl.col("n_stock") <= hi))
            r = summarize(g, f"{lo}-{hi}")
            if r.get("n", 0) >= 10:
                rng = f"{lo}~{hi}" if hi < 999 else f"{lo}+"
                print("    %-8s 只: n=%-6d 平均 %+7.3f%%  t=%+6.2f  胜率 %5.1f%%" % (
                    rng, r["n"], r["mean"] * 100, r["t"], r["win"] * 100))
        print()

    print("=== 判读要点 ===")
    print("  1. D 组 (三层共振) 是否显著优于 A 组 (板块单独)?")
    print("  2. 级别是否单调 (L0<L1<L2<L3)?")
    print("  3. 个股突破个数是否单调 (越多越好)?")
    print("  4. W 敏感性: 不同 W 的结论是否一致?")
    print("  5. 逐年为正比例 —— 比 t 值更能说明稳定性")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

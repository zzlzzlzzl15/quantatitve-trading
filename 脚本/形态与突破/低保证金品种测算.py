"""低保证金成本品种的测算 —— 目标: 10~20 万 + 回撤 ≤10%。

> 2026-12-10 ｜ 对应总策略表 §6 的选项 C。

## 问题

现状 (S1.3): 15 万 + 30 品种 + 目标波动 20% (5 倍杠杆)
    年化 +27.68%  夏普 2.00  **回撤 -15.00%**  保证金 11.25 万 (75% 本金)

**回撤超了 10% 的约束。** 原因是: 品种数少 → 集中度风险 → 回撤深。

## 三条可能的出路

    A. **换低保证金成本的品种** —— 本脚本测这个
       如果某些品种的 (一手名义价值 / 保证金) 比很高, 同样的资金能开更多品种,
       分散度提高 → 回撤下降。

    B. **降目标波动** —— 但那样年化也降 (S1.3 已证: 杠杆放大的是波动不是夏普)

    C. **加一条低相关的腿** —— 已在 S17 验证 (ETF 多资产夏普 1.32)

## 关键口径: 保证金占用

    名义敞口 = 资金 / 目标波动
    单品种名义 = 名义敞口 / 品种数 (等权)
    保证金需求 = 单品种名义 × 保证金率
    一手名义价值 = 价格 × 乘数
    可下手数 = 单品种名义 / 一手名义价值
    可执行 ⟺ 可下手数 ≥ 1

**保证金率**用交易所标准 (2026 年):
    股指期货 (IF/IC/IH/IM): 12% (IH/IM 另按 15%)
    国债期货 (TF/TS/T): 2%
    商品期货: 8%~15% (按品种)

## 输出

    reports/pattern_events/low_margin_variants.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.patterns.futures_smallcap_screen import (  # noqa: E402
    MULTIPLIER, build_adv, load_liquidity,
)

PANEL = ROOT / "data/futures_cn_1d/panel"

# 交易所保证金率 (2026, 保守取上限)
MARGIN_RATE = {
    # 股指期货
    "IF": 0.12, "IC": 0.12, "IH": 0.15, "IM": 0.15,
    # 国债期货 (最低)
    "TF": 0.02, "TS": 0.02,
    # 商品期货 (按品种, 一般 8%~15%)
    "AU": 0.10, "AG": 0.12, "CU": 0.10, "RB": 0.10, "I": 0.13,
    "M": 0.11, "Y": 0.11, "P": 0.11, "C": 0.12, "SC": 0.12,
    "MA": 0.11, "TA": 0.12, "SR": 0.11, "CF": 0.12, "FG": 0.12,
    "SA": 0.12, "OI": 0.11, "AP": 0.11, "CJ": 0.12, "UR": 0.13,
    "SF": 0.12, "SM": 0.12, "PF": 0.12, "PX": 0.12, "PK": 0.11,
    "EC": 0.12, "NR": 0.12, "BR": 0.12, "SS": 0.12, "L": 0.11,
    "PP": 0.11, "EB": 0.11, "PG": 0.12, "PS": 0.12, "SH": 0.13,
    "FU": 0.12, "BU": 0.11, "RU": 0.12, "SP": 0.12, "FG": 0.12,
    "JM": 0.13, "SF": 0.12, "CF": 0.12, "SR": 0.11, "OI": 0.11,
    "TA": 0.12, "MA": 0.11, "ZC": 0.10, "IF": 0.12, "IC": 0.12,
}
DEFAULT_MARGIN = 0.13


def margin_rate(stem: str) -> float:
    return MARGIN_RATE.get(stem, DEFAULT_MARGIN)


def main() -> int:
    adv = build_adv(load_liquidity())
    # 补上股指/国债期货 —— 它们的 ADV 可能不高, 但保证金低
    print("=" * 100)
    print("低保证金成本品种测算 —— 目标 10~20 万 + 回撤 ≤10%")
    print("=" * 100)

    # 各品种的 (一手名义价值, 保证金率, 流动性)
    rows = []
    for r in adv.iter_rows(named=True):
        s = r["stem"]
        px = r["price"]
        lot = px * MULTIPLIER.get(s, 1)
        mr = margin_rate(s)
        rows.append({
            "stem": s, "price": px, "乘数": MULTIPLIER.get(s, 1),
            "一手名义": lot, "保证金率": mr,
            "一手保证金": lot * mr,
            "中位成交量": r["median_volume"],
            "ADV": r["adv_yuan"],
        })
    df = pl.DataFrame(rows)

    # ── 1. 保证金效率排序 (一手保证金越低越好铺开) ──
    print("\n【1】按一手保证金排序 (越低越容易铺开品种)")
    print(f"{'品种':<8} {'价格':>10} {'乘数':>6} {'一手名义':>12} {'保证金率':>8} "
          f"{'一手保证金':>12} {'ADV(元)':>16}")
    for r in df.sort("一手保证金").head(20).iter_rows(named=True):
        print(f"{r['stem']:<8} {r['price']:>10,.1f} {r['乘数']:>6} "
              f"{r['一手名义']:>12,.0f} {r['保证金率']:>7.0%} "
              f"{r['一手保证金']:>12,.0f} {r['ADV']:>16,.0f}")

    # ── 2. 关键对比: 股指期货 vs 商品 ──
    print("\n【2】关键对比: 股指期货 / 国债期货 vs 商品期货")
    for grp, stems in (("股指期货", ["IF", "IC", "IH", "IM"]),
                       ("国债期货", ["TF", "TS"]),
                       ("商品(最活跃)", ["RB", "I", "CU", "M", "Y", "P", "AU", "AG"])):
        sub = df.filter(pl.col("stem").is_in(stems))
        if not sub.height:
            continue
        print(f"\n  【{grp}】")
        for r in sub.sort("一手保证金").iter_rows(named=True):
            print(f"    {r['stem']:<6} 一手名义 {r['一手名义']:>12,.0f}  "
                  f"保证金率 {r['保证金率']:>4.0%}  一手保证金 {r['一手保证金']:>10,.0f}  "
                  f"ADV {r['ADV']:>14,.0f}")

    # ── 3. 资金 → 可开品种数 (含/不含股指) ──
    print("\n【3】给定资金, 各品种组合能开几个 (等权, 目标波动 10%)")
    print(f"{'资金':>9} {'目标波动':>8} {'组合':<16} {'名义敞口':>13} "
          f"{'品种数':>6} {'保证金需求':>12} {'占本金':>7}")
    for capital in (100_000, 150_000, 200_000, 300_000):
        for tv in (0.10, 0.15):
            gross = capital / tv
            for tag, stems in (
                ("商品46", adv["stem"].to_list()),
                ("商品+股指", adv["stem"].to_list() + ["IF", "IC", "IH", "IM"]),
                ("仅股指4", ["IF", "IC", "IH", "IM"]),
            ):
                # 贪心: 按一手保证金从低到高, 逐个加直到加不下
                cand = df.filter(pl.col("stem").is_in(stems)).sort("一手保证金")
                n_ok = 0
                margin_sum = 0.0
                for r in cand.iter_rows(named=True):
                    k = n_ok + 1
                    per = gross / k
                    margin_need = per * r["保证金率"]
                    if margin_need > capital * 0.9:
                        break
                    n_ok += 1
                    margin_sum += margin_need
                print(f"{capital:>9,} {tv:>7.0%} {tag:<16} {gross:>13,.0f} "
                      f"{n_ok:>6} {margin_sum:>12,.0f} {margin_sum/capital:>6.0%}")

    # ── 4. 保证金效率最高的组合 ──
    print("\n【4】按一手保证金排序的品种池 (前 10/20/30 个) —— 各自的保证金需求")
    for capital in (150_000, 200_000):
        for tv in (0.10, 0.15, 0.20):
            gross = capital / tv
            for n in (10, 20, 30):
                cand = df.sort("一手保证金").head(n)
                if cand.height < n:
                    continue
                per = gross / n
                margin_need = float((cand["一手名义"] * cand["保证金率"]).sum() * 0 +
                                    (per * cand["保证金率"]).sum())
                print(f"  {capital:>7,} 波动{tv:>4.0%} {n:>3} 品种: "
                      f"单品种名义 {per:>10,.0f}  保证金 {margin_need:>10,.0f} "
                      f"({margin_need/capital:>4.0%})")

    out = {
        "品种": df.sort("一手保证金").to_dicts(),
        "margin_rate_source": "交易所标准 (2026)",
        "note": "一手保证金 = 价格 × 乘数 × 保证金率",
    }
    (ROOT / "reports/pattern_events/low_margin_variants.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/low_margin_variants.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

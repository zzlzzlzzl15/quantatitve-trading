"""选项 C 决定性检验 —— **只买买得起的品种**, 能否达标?

> 2026-12-11 ｜ 承接 `低保证金品种池测算.py`。

## 前一步的发现

    P7 商品46+股指4 (50 品种): 年化 40.53%  回撤 -11.11%  ← 年化达标, 回撤超
    P9 全商品89+股指4 (93 品种): 年化 33.01%  回撤  -8.83%  ← 回撤达标, 年化差

**但这两个都是"假设全部品种都买得起"的理想结果。**

实测可负担性 (10 万, 30 槽位): 基线 P1 只能买 23/46 (50%)。

## 本脚本: 把"买得起"变成硬约束

    1. 按资金 × 目标波动 × 槽位数, 算出**买得起的品种子集**
    2. 只用这个子集回测
    3. 看年化/回撤落在哪里

这是**实盘口径** —— 不再假设任何买不起的仓位。

## 输出

    reports/pattern_events/affordable_portfolio.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.patterns.低保证金品种池测算 import (  # noqa: E402
    load_prices, margin_rate, run_pool,
)
from quantlab.patterns.futures_smallcap_screen import (  # noqa: E402
    MULTIPLIER, build_adv, load_liquidity,
)

TRADING_DAYS = 244


def affordable_set(stems: list[str], px: dict, capital: float,
                   target_vol: float, slots: int) -> tuple[list[str], dict]:
    """算出买得起的品种子集。

    名义敞口 = 资金 / 目标波动
    单品种预算 = 名义敞口 / 槽位数
    买得起 ⟺ 一手名义 ≤ 单品种预算
    """
    gross = capital / target_vol
    per = gross / max(slots, 1)
    ok, detail = [], {}
    for s in stems:
        p = px.get(s)
        if not p:
            continue
        one = p * MULTIPLIER.get(s, 1)
        detail[s] = {"一手名义": one, "一手保证金": one * margin_rate(s),
                      "买得起": bool(one <= per),
                      "需要的倍数": one / per if per else float("inf")}
        if one <= per:
            ok.append(s)
    return ok, detail


def main() -> int:
    adv = build_adv(load_liquidity())
    px = load_prices()
    commodity = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    all_commodity = adv["stem"].to_list()
    index_fut = ["IF", "IC", "IH", "IM"]
    bond_fut = ["TF", "TS"]

    pools = {
        "P1 商品46": commodity,
        "P7 商品46+股指4": commodity + index_fut,
        "P9 全商品89+股指4": all_commodity + index_fut,
        "P11 全商品89+股指4+国债2": all_commodity + index_fut + bond_fut,
    }

    print("=" * 104)
    print("选项 C 决定性检验 —— 只买买得起的品种 (实盘口径)")
    print("=" * 104)
    print(f"{'资金':>8} {'波动':>5} {'槽位':>4} {'品种池':<22} "
          f"{'买得起':>7} {'年化':>8} {'夏普':>6} {'回撤':>8} {'年化/回撤':>9} {'达标':>6}")

    results = []
    for capital in (100_000, 150_000, 200_000, 300_000):
        for tv in (0.10, 0.12, 0.15, 0.20):
            for slots in (10, 20, 30):
                for pname, stems in pools.items():
                    aff, detail = affordable_set(stems, px, capital, tv, slots)
                    if len(aff) < 10:
                        continue
                    r = run_pool(aff, tv, start="2019-01-01")
                    if not r.get("ok"):
                        continue
                    rpd = r["cagr"] / abs(r["max_dd"]) if r["max_dd"] < 0 else float("nan")
                    ok = "✅" if (r["cagr"] >= 0.40 and r["max_dd"] >= -0.10) else ""
                    print(f"{capital:>8,} {tv:>4.0%} {slots:>4} {pname:<22} "
                          f"{len(aff):>7} {r['cagr']:>7.2%} {r['sharpe']:>6.2f} "
                          f"{r['max_dd']:>7.2%} {rpd:>9.2f} {ok:>6}")
                    results.append({
                        "capital": capital, "target_vol": tv, "slots": slots,
                        "pool": pname, "n_affordable": len(aff),
                        "n_total": len(stems),
                        "cagr": r["cagr"], "vol": r["vol"], "sharpe": r["sharpe"],
                        "max_dd": r["max_dd"], "ret_per_dd": rpd,
                        "meets_target": bool(r["cagr"] >= 0.40 and r["max_dd"] >= -0.10),
                        "affordable": aff,
                    })

    print("\n" + "=" * 104)
    print("★ 达标组合 (年化 ≥40% 且 回撤 ≤10%)")
    print("=" * 104)
    ok = [r for r in results if r["meets_target"]]
    if ok:
        ok.sort(key=lambda r: -r["ret_per_dd"])
        for r in ok[:10]:
            print(f"  {r['capital']:>8,} 波动{r['target_vol']:.0%} 槽位{r['slots']:>2} "
                  f"{r['pool']:<22} 买得起 {r['n_affordable']:>2}/{r['n_total']:<3} "
                  f"年化 {r['cagr']:+.2%} 回撤 {r['max_dd']:.2%} 比 {r['ret_per_dd']:.2f}")
    else:
        print("  ❌ 无达标组合")
        print("\n  最接近的 8 个 (按年化/回撤比):")
        near = sorted(results, key=lambda r: -r["ret_per_dd"])[:8]
        for r in near:
            flags = []
            if r["cagr"] >= 0.40:
                flags.append("年化✅")
            else:
                flags.append(f"年化差{(0.40-r['cagr'])*100:.0f}pp")
            if r["max_dd"] >= -0.10:
                flags.append("回撤✅")
            else:
                flags.append(f"回撤超{(-0.10-r['max_dd'])*100:.0f}pp")
            print(f"  {r['capital']:>8,} 波动{r['target_vol']:.0%} 槽位{r['slots']:>2} "
                  f"{r['pool']:<22} 买得起 {r['n_affordable']:>2}/{r['n_total']:<3} "
                  f"年化 {r['cagr']:+.2%} 回撤 {r['max_dd']:.2%} 比 {r['ret_per_dd']:.2f}"
                  f"  [{', '.join(flags)}]")

    out = {"results": results,
           "note": "硬约束: 只用买得起的品种; 基准 2019 起 (股指数据起点)"}
    (ROOT / "reports/pattern_events/affordable_portfolio.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/affordable_portfolio.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

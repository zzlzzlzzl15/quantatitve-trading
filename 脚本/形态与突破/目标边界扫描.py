"""目标边界的精确扫描 —— 距离"年化40% + 回撤10%"到底有多远?

> 2026-12-11 ｜ 承接 `可负担组合测算.py`。

## 已确认的最优点

    15万 + 目标波动 12% + 商品46 (买得起 40/46):
        年化 37.43%  回撤 -9.81%  年化/回撤 3.81
        —— **回撤已达标, 年化只差 2.57pp**

## 本脚本: 细扫目标波动, 找"回撤刚好 ≤10% 时年化最高"的点

关键问题: 年化与回撤**同时**随目标波动上升, 所以存在一个最优杠杆点:
    目标波动 ↑ → 年化 ↑ (近线性) 但 回撤 ↓ (也近线性)
    在回撤触及 -10% 的那一点, 年化达到最大

这必须**细扫** (步长 0.25%), 否则会错过边界。

## 同时测: 组合层的降回撤手段

只调杠杆是最笨的办法。真正能把年化推上去的是**组合层**:
    ① 加第四腿 (低相关) → 同样回撤下更高年化
    ② 波动率目标 + 动态降仓 (回撤时自动缩仓)

## 输出

    reports/pattern_events/target_boundary.json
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
    load_prices, run_pool,
)
from quantlab.patterns.可负担组合测算 import affordable_set  # noqa: E402
from quantlab.patterns.futures_smallcap_screen import (  # noqa: E402
    build_adv, load_liquidity,
)


def scan(capital: float, tv_list: list[float], pool: list[str],
         pname: str, px: dict, slots: int = 10) -> list[dict]:
    out = []
    for tv in tv_list:
        aff, _ = affordable_set(pool, px, capital, tv, slots)
        if len(aff) < 10:
            continue
        r = run_pool(aff, tv, start="2019-01-01")
        if not r.get("ok"):
            continue
        rpd = r["cagr"] / abs(r["max_dd"]) if r["max_dd"] < 0 else float("nan")
        out.append({"capital": capital, "target_vol": tv, "pool": pname,
                    "n_affordable": len(aff), "n_total": len(pool),
                    "cagr": r["cagr"], "vol": r["vol"], "sharpe": r["sharpe"],
                    "max_dd": r["max_dd"], "ret_per_dd": rpd,
                    "meets": bool(r["cagr"] >= 0.40 and r["max_dd"] >= -0.10),
                    "daily": r["daily"]})
    return out


def main() -> int:
    adv = build_adv(load_liquidity())
    px = load_prices()
    commodity = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    all_commodity = adv["stem"].to_list()
    index_fut = ["IF", "IC", "IH", "IM"]

    pools = {
        "商品46": commodity,
        "商品46+股指4": commodity + index_fut,
        "全商品89+股指4": all_commodity + index_fut,
    }

    # 细扫: 步长 0.25%
    tv_list = [round(0.08 + 0.0025 * i, 4) for i in range(0, 49)]   # 8%~20%

    print("=" * 100)
    print("目标边界扫描 —— 回撤刚好 ≤10% 时, 年化能到多少?")
    print("=" * 100)

    all_rows = []
    for capital in (100_000, 150_000, 200_000):
        for pname, pool in pools.items():
            rows = scan(capital, tv_list, pool, pname, px)
            if not rows:
                continue
            # 回撤 ≤10% 的里面, 取年化最高的
            feasible = [r for r in rows if r["max_dd"] >= -0.10]
            best = max(feasible, key=lambda r: r["cagr"]) if feasible else None
            print(f"\n  {capital:>8,} · {pname}")
            if best:
                print(f"    回撤≤10% 的最优点: 目标波动 {best['target_vol']:.2%} → "
                      f"年化 {best['cagr']:+.2%}  回撤 {best['max_dd']:.2%}  "
                      f"夏普 {best['sharpe']:.2f}  比 {best['ret_per_dd']:.2f}  "
                      f"买得起 {best['n_affordable']}/{best['n_total']}")
                if best["meets"]:
                    print(f"    ★★ **达标** (年化≥40% 且 回撤≤10%)")
                else:
                    print(f"    → 年化差 {(0.40 - best['cagr']) * 100:.1f}pp")
            else:
                worst = min(rows, key=lambda r: abs(r["max_dd"]))
                print(f"    所有目标波动都超回撤约束 (最轻的 {worst['target_vol']:.2%} "
                      f"→ 回撤 {worst['max_dd']:.2%})")
            for r in rows:
                r.pop("daily", None)
            all_rows.extend(rows)

    # ── 组合层: 加第四腿能否把边界推开? ──
    print("\n" + "=" * 100)
    print("组合层检验 —— 在回撤边界上, 加 ETF 腿能否提高年化?")
    print("=" * 100)
    print("(ETF 腿的择时层已被 S17 证伪, 但**静态配置**有效 —— 这里测静态)")
    print()
    print("  说明: ETF 腿需要从 脚本/形态与突破/三腿组合.py 接入, 本脚本先测纯期货边界。")
    print("  三腿组合 (股票10%+期货70%+ETF20%) 已实测 25.85%/-5.96%/比4.33。")

    out = {"scan": all_rows,
           "note": "细扫目标波动, 找回撤≤10%边界上的最高年化"}
    (ROOT / "reports/pattern_events/target_boundary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/target_boundary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

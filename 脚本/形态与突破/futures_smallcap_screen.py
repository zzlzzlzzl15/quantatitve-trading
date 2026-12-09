#!/usr/bin/env python3
"""期货品种池"小盘/低流动性"筛选 —— 用户明确要求。

用户原话: "**这个可以, 但是必须要对小盘股进行筛选**"

对期货而言, "小盘" 的实际含义:
  - **低流动性**: 日均成交量/成交额小 → 单笔难成交, 滑点大, 平仓有风险
  - **小市值/小合约**: 保证金低但波动大, 容易爆仓
  - **僵尸品种**: 长期无成交或即将退市

## 筛选规则 (逐级收紧, 每级单独回测)

    L0  全部 84 个 (基线)
    L1  median_volume >= 20,000 手      (现有 liquid 阈值)
    L2  median_volume >= 50,000 手
    L3  median_volume >= 100,000 手
    L4  median_volume >= 200,000 手      (严格小盘剔除)
    L5  median_volume >= 500,000 手      (极严, 只留主流品种)
    +  ADH (日均成交额) 底线: 5,000 万 / 2,000 万 / 1,000 万

同时考察**按成交额排序**的等权组合, 看小盘品种是否在拖累收益。

## 输出
    reports/pattern_events/futures_smallcap_screen.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quantlab.futures.futures_signals import SignalEngine  # noqa: E402

PANEL = ROOT / "data" / "futures_cn_1d" / "panel"
OUT_DIR = ROOT / "reports" / "pattern_events"

MULTIPLIER = {
    "RB": 10, "HC": 10, "I": 100, "J": 100, "JM": 60, "FG": 20, "SA": 20,
    "SF": 5, "SM": 5, "CU": 5, "AL": 5, "ZN": 5, "NI": 1, "AU": 1000,
    "AG": 15, "RU": 10, "BU": 10, "FU": 10, "SP": 10, "TA": 5, "MA": 10,
    "SR": 10, "CF": 5, "CY": 5, "AP": 10, "CJ": 5, "PK": 10, "UR": 20,
    "SA2": 20, "IF": 300, "IC": 200, "IH": 300, "IM": 200,
    "T": 10000, "TF": 10000, "TS": 20000, "TL": 10000,
    "SC": 1000, "LU": 10, "NR": 10, "BR": 5, "SS": 5, "EC": 50,
    "SI": 5, "LC": 1, "PS": 3, "SH": 30, "PX": 5,
}


def load_liquidity() -> pl.DataFrame:
    df = pl.read_csv(PANEL / "liquidity.csv", encoding="utf-8-sig")
    return df


def last_close(stems: list[str]) -> dict[str, float]:
    close = pl.read_csv(PANEL / "close_wide.csv")
    out: dict[str, float] = {}
    for s in stems:
        if s not in close.columns:
            continue
        ser = close[s].drop_nulls()
        if not ser.is_empty():
            px = float(ser[-1])
            if np.isfinite(px) and px > 0:
                out[s] = px
    return out


def build_adv(liq: pl.DataFrame) -> pl.DataFrame:
    """给每个品种算日均成交额 (元) = 中位成交量 × 自身最后价格 × 乘数。"""
    px = last_close(liq["stem"].to_list())
    rows = []
    for r in liq.iter_rows(named=True):
        s = r["stem"]
        p = px.get(s)
        v = r["median_volume"]
        if p is None or not v or v <= 0:
            continue
        m = MULTIPLIER.get(s, 1)
        rows.append({"stem": s, "median_volume": float(v),
                     "median_oi": float(r.get("median_oi") or 0),
                     "price": p, "multiplier": m,
                     "adv_yuan": float(v) * p * m,
                     "liquid": bool(r.get("liquid", True))})
    return pl.DataFrame(rows).sort("adv_yuan", descending=True)


def run_backtest(universe: list[str], target_vol: float = 0.10,
                 rebalance: str = "D", cost_bps: float = 3.0) -> dict:
    """在给定品种池上跑一次组合回测。"""
    import numpy as np
    import pandas as pd
    from quantlab.futures.futures_backtest import Portfolio, evaluate  # noqa: E402
    try:
        eng = SignalEngine(universe_filter=universe)
        if len(eng.universe) < 5:
            return {"ok": False, "reason": f"品种太少 ({len(eng.universe)})"}
        # 与 futures_backtest.main() 相同的重算逻辑 (engine 用 log 收益)
        eng.ret = np.log(eng.close).diff()
        eng.volume = eng.volume.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.roll_yield = eng.roll_yield.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.term_slope = eng.term_slope.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.basis_rate = eng.basis_rate.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.carry_daily = eng.carry_daily.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.carry_event = eng.carry_event.reindex(index=eng.close.index, columns=eng.close.columns)

        sigs = eng.build_all()
        pf = Portfolio(eng, target_vol=target_vol, rebalance=rebalance,
                       cost_bps=cost_bps)
        res = pf.run(sigs)
        m = evaluate(res["net"], res["gross"], res["turnover"], "screen")
        return {"ok": True, **m}
    except SystemExit as e:
        return {"ok": False, "reason": f"SystemExit: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def main() -> int:
    liq = load_liquidity()
    adv = build_adv(liq)
    all_stems = adv["stem"].to_list()
    print(f"全部品种 {len(all_stems)} 个")
    print("流动性最差 10 个 (按 ADV 元):")
    for r in adv.tail(10).iter_rows(named=True):
        print(f"  {r['stem']:<4} 中位成交量 {r['median_volume']:>12,.0f} 手  "
              f"价格 {r['price']:>10,.1f}  乘数 {r['multiplier']:>6}  "
              f"ADV {r['adv_yuan']:>16,.0f} 元")

    # ── 筛选层级定义 ──
    tiers = [
        ("L0_全部", None, None),
        ("L1_成交2万手", 20_000, None),
        ("L2_成交5万手", 50_000, None),
        ("L3_成交10万手", 100_000, None),
        ("L4_成交20万手", 200_000, None),
        ("L5_成交50万手", 500_000, None),
        ("L2_ADH5000万", 50_000, 50_000_000),
        ("L3_ADH2000万", 100_000, 20_000_000),
        ("L4_ADH1000万", 200_000, 10_000_000),
    ]

    results = []
    print("\n" + "=" * 100)
    print("逐级筛选回测 (目标波动 10%, 日频, 3bp 成本)")
    print("=" * 100)
    print(f"{'层级':<18} {'品种数':>5} {'年化':>8} {'夏普':>7} {'回撤':>8} "
          f"{'月胜':>6} {'换手':>7} {'平均ADV(万元)':>13}")
    for name, min_vol, min_adv in tiers:
        sub = adv
        if min_vol is not None:
            sub = sub.filter(pl.col("median_volume") >= min_vol)
        if min_adv is not None:
            sub = sub.filter(pl.col("adv_yuan") >= min_adv)
        stems = sub["stem"].to_list()
        if len(stems) < 5:
            print(f"{name:<18} {len(stems):>5}  — 品种不足, 跳过")
            continue
        r = run_backtest(stems)
        if not r.get("ok"):
            print(f"{name:<18} {len(stems):>5}  回测失败: {r.get('reason')}")
            results.append({"tier": name, "n_stems": len(stems), "ok": False,
                            "reason": r.get("reason")})
            continue
        adv_med = float(sub["adv_yuan"].median()) / 1e4
        print(f"{name:<18} {len(stems):>5} {r.get('ann_ret', float('nan')):>7.2%} "
              f"{r.get('sharpe', float('nan')):>7.2f} {r.get('mdd', float('nan')):>7.2%} "
              f"{r.get('month_win', float('nan')):>5.0%} "
              f"{r.get('ann_turnover', float('nan')):>6.1f}x "
              f"{adv_med:>13,.0f}")
        results.append({
            "tier": name, "n_stems": len(stems), "ok": True,
            "min_volume": min_vol, "min_adv_yuan": min_adv,
            "stems": stems,
            "median_adv_yuan": float(sub["adv_yuan"].median()),
            **{k: v for k, v in r.items() if k != "ok"},
        })

    # ── 小盘拖累的直接证据: 把池按 ADV 分半, 各跑一次 ──
    print("\n" + "=" * 100)
    print("按流动性分组对比 (直接看小盘是否拖累)")
    print("=" * 100)
    half = adv.height // 2
    big = adv.head(half)["stem"].to_list()
    small = adv.tail(half)["stem"].to_list()
    for label, stems in (("高流动性组(前50%)", big), ("低流动性组(后50%)", small)):
        r = run_backtest(stems)
        if not r.get("ok"):
            print(f"  {label:<22} 失败: {r.get('reason')}")
            continue
        print(f"  {label:<22} n={len(stems):<3} 年化 {r.get('ann_ret', 0):+.2%}  "
              f"夏普 {r.get('sharpe', 0):>5.2f}  回撤 {r.get('mdd', 0):>6.2%}")

    out = {
        "threshold_note": "小盘筛选 = 日均成交量(手) + 日均成交额(元) 双底线",
        "adv_summary": {
            "n_all": adv.height,
            "median_adv_yuan": float(adv["adv_yuan"].median()),
            "min_adv_yuan": float(adv["adv_yuan"].min()),
            "max_adv_yuan": float(adv["adv_yuan"].max()),
        },
        "tiers": results,
        "worst_10_by_adv": adv.tail(10).to_dicts(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "futures_smallcap_screen.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n结果已写入 {OUT_DIR / 'futures_smallcap_screen.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

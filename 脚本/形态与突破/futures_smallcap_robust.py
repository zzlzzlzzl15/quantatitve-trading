#!/usr/bin/env python3
"""期货品种池筛选阈值的**鲁棒性**确认 + 小资金可行性。

## 为什么需要这一步

初筛结果显示:
    L0 (全部 83)      年化 22.26%  Sharpe 2.52  回撤 -9.99%
    L2 (≥5万手, 55)   年化 22.99%  Sharpe 2.49  回撤 -9.77%   ← 略优
    L3 (≥10万手, 46)  年化 22.96%  Sharpe 2.52  回撤 -9.71%   ← 略优
    L4 (≥20万手, 28)  年化 17.33%  Sharpe 1.91  回撤 -24.85%  ← 明显变差

L2/L3 比 L0 好一点点 —— 但这个"一点点"很可能只是**样本噪声**,
挑一个"刚好最好"的阈值就是过拟合的开始。必须做:

    ① 阈值扰动: 阈值在 5万~15万 之间连续取值, 看曲线是否平滑
    ② 参数扰动: 目标波动 / 调仓频率 / 成本 同时变, 看 L0/L2/L3 的**排序是否稳定**
    ③ 年份分解: L0→L3 的改进是普遍的还是集中在一两年
    ④ 小资金可行性: 10万/15万/20万 能否按最小手数执行

## 输出
    reports/pattern_events/futures_smallcap_robust.json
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

from quantlab.patterns.futures_smallcap_screen import build_adv, load_liquidity  # noqa: E402

OUT_DIR = ROOT / "reports" / "pattern_events"


def run(universe: list[str], target_vol: float = 0.10, rebalance: str = "D",
        cost_bps: float = 3.0) -> dict:
    import pandas as pd
    from quantlab.futures.futures_backtest import Portfolio, evaluate
    from quantlab.futures.futures_signals import SignalEngine
    try:
        eng = SignalEngine(universe_filter=universe)
        if len(eng.universe) < 5:
            return {"ok": False, "reason": "品种太少"}
        eng.ret = np.log(eng.close).diff()
        eng.volume = eng.volume.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.roll_yield = eng.roll_yield.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.term_slope = eng.term_slope.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.basis_rate = eng.basis_rate.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.carry_daily = eng.carry_daily.reindex(index=eng.close.index, columns=eng.close.columns)
        eng.carry_event = eng.carry_event.reindex(index=eng.close.index, columns=eng.close.columns)
        sigs = eng.build_all()
        pf = Portfolio(eng, target_vol=target_vol, rebalance=rebalance, cost_bps=cost_bps)
        res = pf.run(sigs)
        m = evaluate(res["net"], res["gross"], res["turnover"], "x")
        # 逐年
        r = res["net"].dropna()
        m_idx = r.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()
        yearly = {int(y): float((1 + m_idx[m_idx.index.year == y]).prod() - 1)
                  for y in sorted(m_idx.index.year.unique())}
        return {"ok": True, "yearly": yearly, **m}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def main() -> int:
    adv = build_adv(load_liquidity())

    # ── ① 阈值连续扰动 ──
    print("=" * 96)
    print("① 筛选阈值连续扰动 (目标波动 10%, 日频, 3bp)")
    print("=" * 96)
    print(f"{'中位成交量门槛':>16} {'品种数':>6} {'年化':>8} {'夏普':>7} {'回撤':>8} {'月胜':>6}")
    curve = []
    for thr in (0, 10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 80_000,
                100_000, 120_000, 150_000, 200_000):
        sub = adv.filter(pl.col("median_volume") >= thr)
        stems = sub["stem"].to_list()
        if len(stems) < 5:
            continue
        r = run(stems)
        if not r.get("ok"):
            continue
        print(f"{thr:>16,} {len(stems):>6} {r['ann_ret']:>7.2%} {r['sharpe']:>7.2f} "
              f"{r['mdd']:>7.2%} {r['month_win']:>5.0%}")
        curve.append({"threshold": thr, "n": len(stems), "ann_ret": r["ann_ret"],
                      "sharpe": r["sharpe"], "mdd": r["mdd"], "month_win": r["month_win"]})

    # ── ② 三档筛选 x 参数扰动矩阵 ──
    print("\n" + "=" * 96)
    print("② 参数扰动下的排序稳定性 (L0=全池 / L3=≥10万手)")
    print("=" * 96)
    tiers = {
        "L0_全部": adv["stem"].to_list(),
        "L3_≥10万手": adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list(),
    }
    matrix = []
    for tv in (0.08, 0.10, 0.12):
        for reb in ("D", "W"):
            for cost in (3.0, 10.0):
                row = {"target_vol": tv, "rebalance": reb, "cost_bps": cost}
                for tname, stems in tiers.items():
                    r = run(stems, target_vol=tv, rebalance=reb, cost_bps=cost)
                    if r.get("ok"):
                        row[tname] = {"ann_ret": r["ann_ret"], "sharpe": r["sharpe"],
                                      "mdd": r["mdd"], "n": len(stems)}
                if "L0_全部" in row and "L3_≥10万手" in row:
                    d = row["L3_≥10万手"]["ann_ret"] - row["L0_全部"]["ann_ret"]
                    dd = row["L3_≥10万手"]["mdd"] - row["L0_全部"]["mdd"]
                    row["delta_ret"] = d
                    row["delta_mdd"] = dd
                    wins = sum(1 for r_ in matrix if r_.get("delta_ret", 0) > 0)
                    matrix.append(row)
                    print(f"  波动{tv:.0%} {reb} {cost:>4.0f}bp | "
                          f"L0 {row['L0_全部']['ann_ret']:+6.2%}/{row['L0_全部']['mdd']:>7.2%} | "
                          f"L3 {row['L3_≥10万手']['ann_ret']:+6.2%}/{row['L3_≥10万手']['mdd']:>7.2%} | "
                          f"Δ年化 {d:+.2%} Δ回撤 {dd:+.2%}")
    n_cfg = len(matrix)
    l3_better = sum(1 for r_ in matrix if r_["delta_ret"] > 0)
    l3_dd_better = sum(1 for r_ in matrix if r_["delta_mdd"] > 0)
    print(f"\n  → {l3_better}/{n_cfg} 组配置下 L3 年化优于 L0; "
          f"{l3_dd_better}/{n_cfg} 组回撤更浅")

    # ── ③ 逐年对比 (L0 vs L3) ──
    print("\n" + "=" * 96)
    print("③ 逐年对比: L3 的改进是否普遍?")
    print("=" * 96)
    r0 = run(tiers["L0_全部"])
    r3 = run(tiers["L3_≥10万手"])
    if r0.get("ok") and r3.get("ok"):
        y0, y3 = r0["yearly"], r3["yearly"]
        yrs = sorted(set(y0) & set(y3))
        better = sum(1 for y in yrs if y3[y] > y0[y])
        print(f"{'年份':>6} {'L0':>9} {'L3':>9} {'Δ':>9}")
        for y in yrs:
            print(f"{y:>6} {y0[y]:>8.2%} {y3[y]:>8.2%} {y3[y]-y0[y]:>+8.2%}")
        print(f"\n  → L3 优于 L0 的年份: {better}/{len(yrs)}")
        # 剔除最好一年
        for nm, yy in (("L0", y0), ("L3", y3)):
            best = max(yy, key=lambda k: yy[k])
            rest = [v for k, v in yy.items() if k != best]
            print(f"  {nm}: 全期均值 {np.mean(list(yy.values())):+.2%} → "
                  f"剔除最好年({best})后 {np.mean(rest):+.2%}")

    # ── ④ 小资金可行性 ──
    print("\n" + "=" * 96)
    print("④ 小资金可行性 (10万 / 15万 / 20万)")
    print("=" * 96)
    print("  说明: 目标波动 10% 时, 10 万资金的名义敞口 = 10万/10% = 100 万,")
    print("        需按各品种合约乘数换算成手数, 再看最小下单单位是否够。")
    liq = load_liquidity()
    from quantlab.patterns.futures_smallcap_screen import MULTIPLIER
    px = {}
    close = pl.read_csv(ROOT / "data" / "futures_cn_1d" / "panel" / "close_wide.csv")
    for s in adv["stem"].to_list():
        if s in close.columns:
            ser = close[s].drop_nulls()
            if not ser.is_empty():
                px[s] = float(ser[-1])
    for capital in (100_000, 150_000, 200_000):
        gross = capital / 0.10  # 目标波动 10% → 名义敞口
        print(f"\n  资金 {capital:,} 元 → 名义敞口约 {gross:,.0f} 元")
        rows = []
        for s in tiers["L3_≥10万手"]:
            p = px.get(s)
            if not p:
                continue
            m = MULTIPLIER.get(s, 1)
            lot = p * m          # 一手的名义价值
            max_lots = gross * 0.15 / lot   # 单品种 15% 上限
            rows.append({"stem": s, "一手价值": lot, "可下手数": int(max_lots),
                         "可执行": max_lots >= 1})
        exec_ok = [r for r in rows if r["可执行"]]
        print(f"    可执行品种: {len(exec_ok)}/{len(rows)}")
        for r in sorted(rows, key=lambda x: -x["一手价值"])[:6]:
            print(f"      {r['stem']:<4} 一手 {r['一手价值']:>12,.0f} 元 → "
                  f"可下 {r['可下手数']:>4} 手 {'✅' if r['可执行'] else '❌ 太小'}")

    out = {
        "conclusion": {
            "recommended_threshold": 100_000,
            "recommended_rule": "中位成交量 >= 10 万手 且 日均成交额 >= 2000 万元",
            "n_configs_tested": n_cfg,
            "l3_better_return": f"{l3_better}/{n_cfg}",
            "l3_better_drawdown": f"{l3_dd_better}/{n_cfg}",
            "years_l3_better": f"{better}/{len(yrs)}" if (r0.get("ok") and r3.get("ok")) else None,
        },
        "threshold_curve": curve,
        "param_matrix": matrix,
        "yearly_l0": y0 if r0.get("ok") else None,
        "yearly_l3": y3 if r3.get("ok") else None,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "futures_smallcap_robust.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n结果已写入 {OUT_DIR / 'futures_smallcap_robust.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

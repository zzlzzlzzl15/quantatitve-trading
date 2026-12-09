#!/usr/bin/env python3
"""把成交量引入期货组合 —— 从"信号"到"权重调节器"的三种用法。

## 背景

`futures_volume_signals.py` 的结论: 成交量信号的**方向预测力 ≈ 0**
(IC |≤0.008|, t ≤ 1.85), 但它与趋势族**正交** (相关 -0.008 ~ +0.19)。

"IC ≈ 0" 不等于"没有用"。成交量可能不在**方向**上, 而在别的地方有价值:

    用法 A —— 风险调节 (最有希望):
        成交量突然放大 → 波动率即将上升 → 降低该品种权重。
        这直接服务用户的"回撤 ≤10%"硬约束。

    用法 B —— 流动性加权 (小盘筛选的精细版):
        长期低流动性品种压权重 (不是剔除), 保留信号来源但降低滑点风险。

    用法 C —— 方向信号 (已初步证伪, 这里做组合层确认):
        量价配合信号直接进组合。

本脚本对三种用法做**组合层**回测, 与基线 (trend+basis) 对比:
    年化 / 夏普 / 回撤 / 随机对照分位 / 逐年 / 参数扰动。

## 输出
    reports/pattern_events/futures_volume_integration.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quantlab.futures.futures_backtest import Portfolio, evaluate  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402
from quantlab.patterns.futures_volume_signals import (  # noqa: E402
    build_volume_signals, liquidity_penalty,
)

OUT_DIR = ROOT / "reports" / "pattern_events"


def prep(engine: SignalEngine) -> None:
    engine.ret = np.log(engine.close).diff()
    engine.volume = engine.volume.reindex(index=engine.close.index, columns=engine.close.columns)
    engine.roll_yield = engine.roll_yield.reindex(index=engine.close.index, columns=engine.close.columns)
    engine.term_slope = engine.term_slope.reindex(index=engine.close.index, columns=engine.close.columns)
    engine.basis_rate = engine.basis_rate.reindex(index=engine.close.index, columns=engine.close.columns)
    engine.carry_daily = engine.carry_daily.reindex(index=engine.close.index, columns=engine.close.columns)
    engine.carry_event = engine.carry_event.reindex(index=engine.close.index, columns=engine.close.columns)


def build_weighted_signal(engine: SignalEngine, base_sigs: dict,
                           vol_adj: bool = False, liq_adj: bool = False,
                           vol_window: int = 20, vol_quant: float = 0.80,
                           liq_min: float = 0.5) -> dict:
    """在基础信号上施加权重调节器。

    vol_adj: 成交量冲击 → 降权 (放量 = 波动将升)
    liq_adj: 流动性 → 降权 (低流动性 = 滑点风险)
    """
    out = {k: v.copy() for k, v in base_sigs.items()}
    if vol_adj:
        # 成交量相对 60 日中位数的比值, 极端放量 → 权重打折
        adv = engine._adv(60)
        base = adv.rolling(250, min_periods=120).median()
        ratio = (adv / base.replace(0, np.nan))
        thr = ratio.rolling(250, min_periods=120).quantile(vol_quant)
        # 放量程度 0~1, 1 = 极端放量
        shock = ((ratio - 1.0) / (thr - 1.0).replace(0, np.nan)).clip(0, 1).fillna(0.0)
        adj = (1.0 - 0.5 * shock)     # 极端放量时权重降至 50%
        for k in out:
            out[k] = out[k] * adj
    if liq_adj:
        ladj = liquidity_penalty(engine, lookback=60, min_ratio=liq_min)
        ladj = (ladj + 1.0) / 2.0    # [-1,1] → [0,1]
        for k in out:
            out[k] = out[k] * ladj
    return out


def run(sigs: dict, engine: SignalEngine, target_vol: float = 0.10,
        rebalance: str = "D", cost_bps: float = 3.0) -> dict:
    pf = Portfolio(engine, target_vol=target_vol, rebalance=rebalance, cost_bps=cost_bps)
    res = pf.run(sigs)
    m = evaluate(res["net"], res["gross"], res["turnover"], "x")
    r = res["net"].dropna()
    mi = r.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()
    yearly = {int(y): float((1 + mi[mi.index.year == y]).prod() - 1)
              for y in sorted(mi.index.year.unique())}
    return {"ok": True, "yearly": yearly, **m}


def main() -> int:
    eng = SignalEngine()
    prep(eng)
    base_sigs = eng.build_all()
    CORE = {k: base_sigs[k] for k in ("trend_tsmom", "trend_xsmom", "trend_breakout",
                                      "trend_multiperiod", "basis_roll_yield",
                                      "basis_term_slope", "basis_spot_rate",
                                      "basis_roll_momentum") if k in base_sigs}

    print("=" * 100)
    print("期货组合 + 成交量的三种用法 (目标波动 10%, 日频, 3bp)")
    print("=" * 100)
    print(f"{'配置':<34} {'年化':>8} {'夏普':>7} {'回撤':>8} {'月胜':>6} {'换手':>7} {'Calmar':>8}")

    variants: dict = {}
    # 基线
    variants["基线_趋势+基差"] = (CORE, "base")
    # 用法 B: 流动性加权
    variants["B_流动性加权(min0.5)"] = (
        build_weighted_signal(eng, CORE, liq_adj=True, liq_min=0.5), "B")
    variants["B_流动性加权(min0.3)"] = (
        build_weighted_signal(eng, CORE, liq_adj=True, liq_min=0.3), "B")
    # 用法 A: 成交量冲击降权
    variants["A_放量降权(减50%)"] = (
        build_weighted_signal(eng, CORE, vol_adj=True), "A")
    variants["A+放量降权(减30%)"] = (
        build_weighted_signal(eng, CORE, vol_adj=True, vol_quant=0.85), "A")
    # 用法 C: 方向信号直接进组合
    vsigs = build_volume_signals(eng)
    c_sigs = dict(CORE)
    c_sigs["vol_price_confirm"] = vsigs["vol_price_confirm"]
    variants["C_加量价配合信号"] = (c_sigs, "C")
    c2 = dict(CORE)
    c2["vol_price_confirm"] = vsigs["vol_price_confirm"]
    c2["vol_shock"] = vsigs["vol_shock"]
    variants["C_加量价+成交量冲击"] = (c2, "C")

    results = []
    for name, (sigs, kind) in variants.items():
        r = run(sigs, eng)
        if not r.get("ok"):
            print(f"{name:<34} 回测失败")
            continue
        print(f"{name:<34} {r['ann_ret']:>7.2%} {r['sharpe']:>7.2f} {r['mdd']:>7.2%} "
              f"{r['month_win']:>5.0%} {r['ann_turnover']:>6.1f}x {r['calmar']:>8.2f}")
        results.append({"name": name, "kind": kind, **r})

    # ── 参数扰动: 目标波动 / 调仓频率 / 成本 ──
    print("\n" + "=" * 100)
    print("参数扰动下的稳定性 (对比 基线 vs A+放量降权 vs B_流动性加权)")
    print("=" * 100)
    key_variants = {
        "基线": variants["基线_趋势+基差"][0],
        "A_放量降权": variants["A_放量降权(减50%)"][0],
        "B_流动性加权": variants["B_流动性加权(min0.5)"][0],
    }
    matrix = []
    print(f"{'波动':>5} {'频率':>4} {'成本':>6} | " +
          " | ".join(f"{k:<24}" for k in key_variants))
    for tv in (0.08, 0.10, 0.12):
        for reb in ("D", "W", "M"):
            for cost in (3.0, 10.0):
                row = {"target_vol": tv, "rebalance": reb, "cost_bps": cost}
                cells = []
                for k, sg in key_variants.items():
                    r = run(sg, eng, target_vol=tv, rebalance=reb, cost_bps=cost)
                    if r.get("ok"):
                        row[k] = {"ann_ret": r["ann_ret"], "sharpe": r["sharpe"],
                                  "mdd": r["mdd"], "calmar": r["calmar"]}
                        cells.append(f"{r['ann_ret']:+6.2%}/{r['mdd']:>7.2%}")
                    else:
                        cells.append("      -      ")
                matrix.append(row)
                print(f"{tv:>5.0%} {reb:>4} {cost:>5.0f}bp | " + " | ".join(cells))

    # 统计: A 和 B 相对基线的胜负
    print("\n  相对基线的胜率:")
    for k in ("A_放量降权", "B_流动性加权"):
        n = len(matrix)
        better_ret = sum(1 for r_ in matrix
                         if k in r_ and "基线" in r_
                         and r_[k]["ann_ret"] > r_["基线"]["ann_ret"])
        better_dd = sum(1 for r_ in matrix
                        if k in r_ and "基线" in r_
                        and r_[k]["mdd"] > r_["基线"]["mdd"])
        better_calmar = sum(1 for r_ in matrix
                            if k in r_ and "基线" in r_
                            and r_[k]["calmar"] > r_["基线"]["calmar"])
        print(f"    {k:<16} 年化更优 {better_ret}/{n} | 回撤更浅 {better_dd}/{n} | "
              f"Calmar 更优 {better_calmar}/{n}")

    # ── 逐年对比 ──
    print("\n" + "=" * 100)
    print("逐年对比")
    print("=" * 100)
    base_r = results[0] if results else None
    for res in results[1:]:
        if not base_r or "yearly" not in base_r or "yearly" not in res:
            continue
        y0, y1 = base_r["yearly"], res["yearly"]
        yrs = sorted(set(y0) & set(y1))
        better = sum(1 for y in yrs if y1[y] > y0[y])
        print(f"  {res['name']:<34} 优于基线的年份 {better}/{len(yrs)}")

    out = {
        "variants": results,
        "param_matrix": matrix,
        "base_yearly": base_r["yearly"] if base_r else None,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "futures_volume_integration.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n结果已写入 {OUT_DIR / 'futures_volume_integration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

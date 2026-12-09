"""S1.3 —— 期货趋势跟踪的**小资金可行性** (10~20 万)。

> 2026-12-09 ｜ 对应总策略表 S1.3。**这是 S16 能否落地的关键瓶颈。**

## 问题

S16 (股票+期货对冲) 的组合结果很好 (年化 24.37%, 回撤 -6.55%, 夏普 3.22),
但期货腿要开 **46 个品种**的趋势仓位。10~20 万本金能不能做到?

**约束不只是保证金, 还有"最小手数"**: 很多商品合约一手的名义价值就超过
单品种的合理敞口 —— 那时候**要么超配(风险集中), 要么买不了**。

## 本脚本回答三个问题

  1. **品种数与资金量的匹配**: 资金越少, 最多能开几个品种?
     → 算出"每品种至少 1 手"所需的最小资金。

  2. **品种数对策略指标的影响**: 从 46 个砍到 8 个, 年化/夏普/回撤会怎样?
     → 若砍到 8 个还能保住大部分收益, 就有戏; 否则必须加杠杆。

  3. **杠杆倍数**: 若品种数少但单品种敞口放大, 收益能否补回来?
     → 测"品种数 × 杠杆"的组合矩阵, 看**同样的资金**下哪种最优。

## 关键口径

    名义敞口 = 资金 / 目标波动        (目标波动 10% → 10 倍名义)
    单品种敞口 = 名义敞口 × 权重
    可下手数 = 单品种敞口 / (价格 × 乘数)
    可执行 ⟺ 可下手数 ≥ 1

## 输出

    reports/pattern_events/futures_small_cap.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.futures.futures_backtest import Portfolio  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402
from quantlab.patterns.futures_smallcap_screen import (  # noqa: E402
    MULTIPLIER, build_adv, load_liquidity,
)
from quantlab.patterns.futures_volume_integration import (  # noqa: E402
    build_weighted_signal,
)

TRADING_DAYS = 244
# 期货保证金率 (保守估计: 交易所标准 + 2~5% 缓冲)
MARGIN_RATE = 0.15
FUT_FEE_BPS = 3.0


def last_px(stems: list[str]) -> dict[str, float]:
    close = pl.read_csv(ROOT / "data/futures_cn_1d/panel/close_wide.csv")
    out = {}
    for s in stems:
        if s in close.columns:
            ser = close[s].drop_nulls()
            if not ser.is_empty():
                px = float(ser[-1])
                if np.isfinite(px) and px > 0:
                    out[s] = px
    return out


def build_engine(stems: list[str]) -> SignalEngine:
    eng = SignalEngine(universe_filter=stems)
    eng.ret = np.log(eng.close).diff()
    for a in ("volume", "roll_yield", "term_slope", "basis_rate",
              "carry_daily", "carry_event"):
        setattr(eng, a, getattr(eng, a).reindex(index=eng.close.index,
                                                columns=eng.close.columns))
    return eng


def run_backtest(stems: list[str], target_vol: float = 0.10) -> dict:
    if len(stems) < 3:
        return {"ok": False, "reason": "品种太少"}
    try:
        eng = build_engine(stems)
        sigs = build_weighted_signal(eng, eng.build_all(), vol_adj=True,
                                      vol_quant=0.85)
        pf = Portfolio(eng, target_vol=target_vol, rebalance="D",
                       cost_bps=FUT_FEE_BPS)
        res = pf.run(sigs)
        net = res["net"].dropna()
        nav = (1 + net).cumprod()
        dd = nav / nav.cummax() - 1.0
        cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(net)) - 1)
        vol = float(net.std(ddof=1) * np.sqrt(TRADING_DAYS))
        return {"ok": True, "cagr": cagr, "vol": vol,
                "sharpe": cagr / vol if vol > 0 else float("nan"),
                "max_dd": float(dd.min()),
                "n_days": int(len(net)),
                "ann_turnover": float(res["turnover"].mean() * TRADING_DAYS)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def main() -> int:
    adv = build_adv(load_liquidity())
    # 按 ADV 排序, 优先流动性好的 (小资金最需要)
    adv = adv.sort("adv_yuan", descending=True)
    px = last_px(adv["stem"].to_list())

    print("=" * 92)
    print("S1.3 —— 期货趋势跟踪的小资金可行性")
    print("=" * 92)

    # ── 1. 品种数 vs 资金量 ──
    print("\n【1】各资金量下, 能开几个品种 (目标波动 10%, 等权)")
    print(f"{'资金':>10} {'名义敞口':>12} {'保证金需求':>12} {'可开品种数':>12} "
          f"{'最大单品种手数':>14}")
    rows_cap = []
    for capital in (100_000, 150_000, 200_000, 300_000, 500_000, 1_000_000):
        gross = capital / 0.10
        margin_need = gross * MARGIN_RATE
        n_ok = 0
        max_lots = []
        for r in adv.iter_rows(named=True):
            s = r["stem"]
            p = px.get(s)
            if p is None:
                continue
            lot_value = p * MULTIPLIER.get(s, 1)
            # 等权时单品种敞口
            # 先估: 假设能开 k 个, 单品种敞口 = gross/k
            # 用贪心: 按流动性从高到低, 每加一个品种分薄
            k = n_ok + 1
            per = gross / k
            lots = int(per / lot_value)
            if lots >= 1:
                n_ok += 1
                max_lots.append(lots)
            else:
                break
        print(f"{capital:>10,} {gross:>12,.0f} {margin_need:>12,.0f} "
              f"{n_ok:>12} {max(max_lots) if max_lots else 0:>14}")
        rows_cap.append({"capital": capital, "gross": gross,
                         "margin_need": margin_need, "n_feasible": n_ok,
                         "max_lots": max(max_lots) if max_lots else 0})

    # ── 2. 品种数对指标的影响 ──
    print("\n【2】品种数 vs 策略指标 (按流动性从高到低取前 N 个)")
    print(f"{'品种数':>7} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} {'年换手':>8}")
    rows_n = []
    for n_stems in (10, 12, 16, 20, 30, 46):
        stems = adv.head(n_stems)["stem"].to_list()
        r = run_backtest(stems)
        if not r.get("ok"):
            print(f"{n_stems:>7}  失败: {r.get('reason')}")
            continue
        print(f"{n_stems:>7} {r['cagr']:>7.2%} {r['vol']:>6.2%} "
              f"{r['sharpe']:>7.2f} {r['max_dd']:>7.2%} {r['ann_turnover']:>7.1f}x")
        rows_n.append({"n_stems": n_stems, **r})

    # ── 3. 品种数 × 杠杆 矩阵 (同样的资金) ──
    print("\n【3】小资金的正解: 少品种 + 高杠杆 (资金固定 15 万)")
    capital = 150_000
    print(f"    资金 {capital:,} 元, 名义敞口 = 资金/目标波动")
    print(f"\n{'品种数':>7} {'目标波动':>9} {'杠杆倍数':>9} {'年化':>8} {'波动':>7} "
          f"{'夏普':>7} {'回撤':>8} {'保证金':>11}")
    rows_m = []
    for n_stems in (10, 12, 16, 20, 30):
        stems = adv.head(n_stems)["stem"].to_list()
        for tv in (0.10, 0.20, 0.30, 0.40):
            r = run_backtest(stems, target_vol=tv)
            if not r.get("ok"):
                continue
            gross = capital / tv
            margin = gross * MARGIN_RATE
            leverage = gross / capital
            print(f"{n_stems:>7} {tv:>8.0%} {leverage:>8.1f}x {r['cagr']:>7.2%} "
                  f"{r['vol']:>6.2%} {r['sharpe']:>7.2f} {r['max_dd']:>7.2%} "
                  f"{margin:>10,.0f}")
            rows_m.append({"n_stems": n_stems, "target_vol": tv,
                           "leverage": leverage, "capital": capital,
                           "margin_need": margin, **r})

    # ── 4. 结论 ──
    print("\n【4】结论")
    print("  注: 截面信号要求 ≥10 个有效品种 (min_cross_section=10),")
    print("      少于 10 个时全部信号被置 0 —— 所以品种数下限是 10。")
    if rows_n:
        best_n = max(rows_n, key=lambda r: r["sharpe"])
        print(f"  · 品种数对夏普的影响: 最优 {best_n['n_stems']} 个 "
              f"(夏普 {best_n['sharpe']:.2f}, 年化 {best_n['cagr']:.2%}, "
              f"回撤 {best_n['max_dd']:.2%})")
        full = next((r for r in rows_n if r["n_stems"] == 46), None)
        if full and best_n["n_stems"] != 46:
            print(f"    46 个品种: 夏普 {full['sharpe']:.2f}  "
                  f"→ 砍到 {best_n['n_stems']} 个后 {best_n['sharpe']:.2f} "
                  f"(保留 {best_n['sharpe']/full['sharpe']:.0%})")
    if rows_m:
        feasible = [r for r in rows_m if r["margin_need"] <= capital * 1.2]
        if feasible:
            b = max(feasible, key=lambda r: r["sharpe"])
            print(f"  · 保证金可承受 (≤资金×1.2) 的最优: {b['n_stems']} 品种 + "
                  f"目标波动 {b['target_vol']:.0%} (杠杆 {b['leverage']:.1f}x)")
            print(f"    年化 {b['cagr']:.2%}  波动 {b['vol']:.2%}  "
                  f"夏普 {b['sharpe']:.2f}  回撤 {b['max_dd']:.2%}")
            print(f"    保证金需求 {b['margin_need']:,.0f} 元 "
                  f"(资金 {capital:,} 的 {b['margin_need']/capital:.0%})")

    out = {"capacity_by_capital": rows_cap,
           "perf_by_n_stems": rows_n,
           "leverage_matrix": rows_m,
           "margin_rate_assumed": MARGIN_RATE}
    (ROOT / "reports/pattern_events/futures_small_cap.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/futures_small_cap.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

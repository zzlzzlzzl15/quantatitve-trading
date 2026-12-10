"""低保证金品种池的**实际回测** —— 用真实策略跑, 而不是算术推导。

> 2026-12-10 ｜ 选项 C 的落地检验。

## 上一版 (低保证金品种测算.py) 的问题

它只算了"能不能开仓" (保证金够不够), 没算**开了之后表现如何**。
而这才是关键: 加了国债期货/股指期货, 组合的收益和回撤会怎么变?

## 本脚本

对不同的品种池, 跑**完全相同**的期货策略 (趋势+基差+小盘筛选+放量降权),
只改品种池, 看:
    年化 / 波动 / 夏普 / 回撤 / 保证金需求 (按目标波动折算)

## 品种池设计

    P1  商品46 (≥10万手)                  —— 现状基线
    P2  商品46 + 股指4 + 国债2             —— 加低保证金品种
    P3  仅股指4 (IF/IC/IH/IM)               —— 纯股指
    P4  商品46 + 国债2                     —— 只加国债
    P5  商品46 + 股指4                     —— 只加股指
    P6  低保证金优先 (按一手保证金排序)      —— 极端分散
    P7  商品46 + 股指4 + 国债2 + 商品全池    —— 尽量多

## 关键

股指期货 IF/IC/IH/IM 的数据从 **2018-12** 才开始 (本仓面板限制),
所以涉及它们的池子只能测 2019 起 —— **必须与基线同期对比**, 否则是时段作弊。

## 输出

    reports/pattern_events/low_margin_backtest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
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
MARGIN_RATE = {
    "IF": 0.12, "IC": 0.12, "IH": 0.15, "IM": 0.15,
    "TF": 0.02, "TS": 0.02,
}


def margin_rate(s: str) -> float:
    return MARGIN_RATE.get(s, 0.13)


def prep(eng: SignalEngine) -> None:
    eng.ret = np.log(eng.close).diff()
    for a in ("volume", "roll_yield", "term_slope", "basis_rate",
              "carry_daily", "carry_event"):
        setattr(eng, a, getattr(eng, a).reindex(index=eng.close.index,
                                                columns=eng.close.columns))


def run_pool(stems: list[str], target_vol: float, start: str | None = None,
             cost_bps: float = 3.0) -> dict:
    """在给定品种池上跑策略。"""
    if len(stems) < 3:
        return {"ok": False, "reason": f"品种太少 ({len(stems)})"}
    try:
        eng = SignalEngine(universe_filter=stems)
        prep(eng)
        if start:
            idx = eng.close.index >= start
            eng.close = eng.close.loc[idx]
            eng.ret = np.log(eng.close).diff()
            for a in ("volume", "roll_yield", "term_slope", "basis_rate",
                      "carry_daily", "carry_event"):
                setattr(eng, a, getattr(eng, a).reindex(
                    index=eng.close.index, columns=eng.close.columns))
        sigs = build_weighted_signal(eng, eng.build_all(), vol_adj=True,
                                      vol_quant=0.85)
        pf = Portfolio(eng, target_vol=target_vol, rebalance="D",
                       cost_bps=cost_bps)
        res = pf.run(sigs)
        net = res["net"].dropna()
        if len(net) < 200:
            return {"ok": False, "reason": f"数据不足 ({len(net)} 天)"}
        nav = (1 + net).cumprod()
        dd = nav / nav.cummax() - 1.0
        cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(net)) - 1)
        vol = float(net.std(ddof=1) * np.sqrt(TRADING_DAYS))
        return {
            "ok": True, "n_stems": len(stems), "n_days": int(len(net)),
            "start": str(net.index[0].date()), "end": str(net.index[-1].date()),
            "cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()),
            "calmar": cagr / abs(dd.min()) if dd.min() < 0 else float("nan"),
            "ann_turnover": float(res["turnover"].mean() * TRADING_DAYS),
            "daily": net.to_numpy(),
            "dates": net.index,
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def main() -> int:
    adv = build_adv(load_liquidity())
    commodity = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    all_commodity = adv["stem"].to_list()
    index_fut = ["IF", "IC", "IH", "IM"]
    bond_fut = ["TF", "TS"]

    pools = {
        "P1 商品46(基线)": commodity,
        "P2 商品46+股指4+国债2": commodity + index_fut + bond_fut,
        "P3 仅股指4": index_fut,
        "P4 商品46+国债2": commodity + bond_fut,
        "P5 商品46+股指4": commodity + index_fut,
        "P6 商品全池+股指+国债": all_commodity + index_fut + bond_fut,
    }

    print("=" * 104)
    print("低保证金品种池回测 —— 用真实策略, 不只是算术")
    print("=" * 104)
    print(f"{'品种池':<24} {'品种数':>6} {'年化':>8} {'波动':>7} {'夏普':>7} "
          f"{'回撤':>9} {'区间':>24}")

    results = {}
    for name, stems in pools.items():
        r = run_pool(stems, 0.10)
        if not r.get("ok"):
            print(f"{name:<24} 失败: {r.get('reason')}")
            continue
        results[name] = r
        print(f"{name:<24} {r['n_stems']:>6} {r['cagr']:>7.2%} {r['vol']:>6.2%} "
              f"{r['sharpe']:>7.2f} {r['max_dd']:>8.2%} "
              f"{r['start']}~{r['end']:>12}")

    # ── 同期对比 (2019 起, 因为股指从 2018-12 才有数据) ──
    print("\n" + "=" * 104)
    print("★ 同期对比 (2019-01-01 起, 避免时段作弊)")
    print("=" * 104)
    print(f"{'品种池':<24} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>9} "
          f"{'年化/回撤':>9}")
    sync = {}
    for name, stems in pools.items():
        r = run_pool(stems, 0.10, start="2019-01-01")
        if not r.get("ok"):
            print(f"{name:<24} 失败: {r.get('reason')}")
            continue
        sync[name] = r
        rpd = r["cagr"] / abs(r["max_dd"]) if r["max_dd"] < 0 else float("nan")
        print(f"{name:<24} {r['cagr']:>7.2%} {r['vol']:>6.2%} {r['sharpe']:>7.2f} "
              f"{r['max_dd']:>8.2%} {rpd:>9.2f}")

    # ── 保证金需求 (按目标波动折算到各资金量) ──
    print("\n" + "=" * 104)
    print("★ 保证金需求 (等权, 名义敞口 = 资金/目标波动)")
    print("=" * 104)
    px_map = {r["stem"]: r["price"] for r in adv.iter_rows(named=True)}
    close = pl.read_csv(ROOT / "data/futures_cn_1d/panel/close_wide.csv")
    for s in index_fut + bond_fut:
        if s in close.columns:
            ser = close[s].drop_nulls()
            if len(ser):
                px_map[s] = float(ser[-1])

    print(f"{'品种池':<24} {'资金':>9} {'目标波动':>8} {'名义敞口':>12} "
          f"{'保证金':>11} {'占本金':>7} {'可执行品种':>9}")
    for name, stems in pools.items():
        for capital in (100_000, 150_000, 200_000):
            for tv in (0.10, 0.15, 0.20):
                gross = capital / tv
                per = gross / max(len(stems), 1)
                mr = sum(per * margin_rate(s) for s in stems)
                # 可执行品种数: 单品种名义 ≥ 一手保证金
                exec_n = 0
                for s in stems:
                    lot = px_map.get(s)
                    if not lot:
                        continue
                    one_margin = lot * MULTIPLIER.get(s, 1) * margin_rate(s)
                    if per >= one_margin:
                        exec_n += 1
                print(f"{name:<24} {capital:>9,} {tv:>7.0%} {gross:>12,.0f} "
                      f"{mr:>11,.0f} {mr/capital:>6.0%} {exec_n:>9}")

    out = {
        "全区间": {k: {kk: vv for kk, vv in v.items()
                       if kk not in ("daily", "dates")} for k, v in results.items()},
        "同期2019起": {k: {kk: vv for kk, vv in v.items()
                          if kk not in ("daily", "dates")} for k, v in sync.items()},
        "margin_rates": MARGIN_RATE,
        "note": "股指期货数据从 2018-12 起, 含股指的池子必须同期对比",
    }
    (ROOT / "reports/pattern_events/low_margin_backtest.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/low_margin_backtest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

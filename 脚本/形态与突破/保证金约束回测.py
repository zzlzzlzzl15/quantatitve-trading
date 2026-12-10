"""保证金**约束**下的组合回测 —— 真正回答 "10~20 万能不能做"。

> 2026-12-10 ｜ 选项 C 的最终检验。

## 前面两版的问题

    低保证金品种测算.py   —— 只算"保证金够不够"的算术, 没跑策略
    低保证金组合回测.py   —— 跑了策略, 但**假设全部品种都能按目标权重持有**
                             (实际有些品种一手就超过单品种预算)

## 本脚本: 真实的约束

    1. 给定资金 C 与目标波动 tv:
         名义敞口 = C / tv
         单品种预算 = 名义敞口 / 候选品种数
    2. **逐品种检查**: 一手保证金 > 单品种预算 → 该品种**买不了**, 剔除
    3. 剩下的品种里, 再按流动性排序取前 K 个 (K 可配)
    4. 跑真实策略 (趋势+基差+小盘筛选+放量降权)
    5. 检查最终保证金占用是否 ≤ C (含波动率缩放后的实际权重)

**这才是实盘可行性。**

## 关键: 波动率缩放后, 实际占用会低于名义值

策略有波动率目标 → 组合波动被压到 tv → 实际名义敞口 = 资金 (而不是 资金/tv)。
所以保证金需求要按**实际持仓权重**算, 不能按名义。

本脚本直接读回测的 held_weights, 按真实权重算保证金。

## 输出

    reports/pattern_events/margin_constrained.json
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
MARGIN_RATE = {"IF": 0.12, "IC": 0.12, "IH": 0.15, "IM": 0.15,
               "TF": 0.02, "TS": 0.02}


def margin_rate(s: str) -> float:
    return MARGIN_RATE.get(s, 0.13)


def prep(eng: SignalEngine) -> None:
    eng.ret = np.log(eng.close).diff()
    for a in ("volume", "roll_yield", "term_slope", "basis_rate",
              "carry_daily", "carry_event"):
        setattr(eng, a, getattr(eng, a).reindex(index=eng.close.index,
                                                columns=eng.close.columns))


def run_capped(capital: float, target_vol: float, candidates: list[str],
                px: dict, adv_map: dict, start: str = "2019-01-01",
                max_k: int = 60, cost_bps: float = 3.0) -> dict:
    """给定资金, 剔除买不起的品种, 跑策略, 算真实保证金占用。"""
    gross = capital / target_vol
    # 逐品种检查: 该品种分到的**价值**能不能买得起一手
    #
    # 语义 (qlib Portfolio): w_i 是"该品种占组合价值的比例",
    #   合约数_i = 资本 × w_i / (price_i × mult_i)
    #   买得起 ⟺ 合约数_i ≥ 1 ⟺ 资本 × w_i ≥ price_i × mult_i (一手名义)
    #   即: **一手名义价值 ≤ 该品种分到的价值**
    #
    # 事前不知道 w_i, 用等权 1/N 保守估计。
    # ⚠️ 注意: 约束的是**一手名义** (不是一手保证金) ——
    #    因为杠杆来自 Σ|w|, 而保证金是名义 × 保证金率。
    affordable = []
    per_value = capital / max(len(candidates), 1)
    for s in candidates:
        p = px.get(s)
        if not p:
            continue
        one_notional = p * MULTIPLIER.get(s, 1)
        if one_notional <= per_value:
            affordable.append(s)
    if len(affordable) < 10:
        return {"ok": False,
                "reason": f"买得起的品种太少 ({len(affordable)})",
                "affordable": len(affordable)}
    # 按流动性取前 max_k 个
    affordable.sort(key=lambda s: -adv_map.get(s, 0))
    stems = affordable[:max_k]

    try:
        eng = SignalEngine(universe_filter=stems)
        prep(eng)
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
        held = res["held_weights"].dropna(how="all")
        if len(net) < 200:
            return {"ok": False, "reason": f"数据不足 ({len(net)} 天)"}
        nav = (1 + net).cumprod()
        dd = nav / nav.cummax() - 1.0
        cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(net)) - 1)
        vol = float(net.std(ddof=1) * np.sqrt(TRADING_DAYS))

        # 真实保证金占用
        # ⚠️⚠️ **权重语义** (qlib Portfolio.to_weights + run):
        #     1. raw = signal × inv_vol
        #     2. w = raw / Σ|raw|              → Σ|w| = 1 (满仓)
        #     3. w = w × (target_vol/realized_vol) → Σ|w| = 杠杆倍数
        #     组合收益 = Σ(w_i × ret_i), ret_i 是**收益率**
        #     → w_i 是"该品种占**组合价值**的比例"
        #     → 合约数_i = 资本×w_i×(price_i×mult_i) / (price_i×mult_i) = 资本×w_i / 一手价值
        #     → 名义敞口_i = 合约数_i × 一手价值 = 资本 × |w_i|   ← price/mult 抵消!
        #     → **保证金 = 资本 × Σ(|w_i| × 保证金率_i)**
        #        **杠杆   = Σ|w_i|**
        margin_series = []
        notional_series = []
        gross_series = []
        for dt, row in held.iterrows():
            nz = row.dropna()
            nz = nz[nz != 0]
            if len(nz) == 0:
                margin_series.append(0.0)
                notional_series.append(0.0)
                gross_series.append(0.0)
                continue
            marg = capital * float(sum(abs(w) * margin_rate(s)
                                       for s, w in nz.items()))
            notional = capital * float(nz.abs().sum())
            margin_series.append(marg)
            notional_series.append(notional)
            gross_series.append(float(nz.abs().sum()))
        med_margin = float(np.median(margin_series)) if margin_series else 0.0
        med_notional = float(np.median(notional_series)) if notional_series else 0.0
        med_gross_w = float(np.median(gross_series)) if gross_series else 0.0
        margin_ratio = med_margin / capital if capital else float("nan")
        implied_lev = med_notional / capital if capital else float("nan")

        return {
            "ok": True, "n_candidates": len(candidates),
            "n_affordable": len(affordable), "n_used": len(stems),
            "cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()),
            "calmar": cagr / abs(dd.min()) if dd.min() < 0 else float("nan"),
            "ann_turnover": float(res["turnover"].mean() * TRADING_DAYS),
            "median_margin": med_margin,
            "median_notional": med_notional,
            "median_gross_weight": med_gross_w,
            "implied_leverage": implied_lev,
            "margin_ratio": margin_ratio,
            "stems": stems,
            "daily": net.to_numpy(),
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def main() -> int:
    adv = build_adv(load_liquidity())
    adv_map = {r["stem"]: r["adv_yuan"] for r in adv.iter_rows(named=True)}
    px = {r["stem"]: r["price"] for r in adv.iter_rows(named=True)}
    close = pl.read_csv(ROOT / "data/futures_cn_1d/panel/close_wide.csv")
    for s in ["IF", "IC", "IH", "IM", "TF", "TS"]:
        if s in close.columns:
            ser = close[s].drop_nulls()
            if len(ser):
                px[s] = float(ser[-1])
                adv_map.setdefault(s, 1e11)   # 股指/国债流动性极好

    commodity = adv["stem"].to_list()
    liquid = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    pools = {
        "商品全池": commodity,
        "商品46+股指+国债": commodity + ["IF", "IC", "IH", "IM", "TF", "TS"],
        "商品46": liquid,
    }

    print("=" * 108)
    print("保证金约束下的组合回测 —— 10~20 万能不能真的做")
    print("=" * 108)
    print(f"{'资金':>8} {'目标波动':>7} {'品种池':<18} {'可用':>5} {'年化':>8} "
          f"{'夏普':>7} {'回撤':>9} {'实际保证金':>11} {'占本金':>7}")

    results = []
    for capital in (100_000, 150_000, 200_000, 300_000):
        for tv in (0.08, 0.10, 0.12, 0.15, 0.20):
            for pname, stems in pools.items():
                r = run_capped(capital, tv, stems, px, adv_map)
                if not r.get("ok"):
                    continue
                results.append({"capital": capital, "target_vol": tv,
                                "pool": pname, **r})
                print(f"{capital:>8,} {tv:>6.0%} {pname:<18} "
                      f"{r['n_used']:>5} {r['cagr']:>7.2%} {r['sharpe']:>7.2f} "
                      f"{r['max_dd']:>8.2%} {r['median_margin']:>11,.0f} "
                      f"{r['margin_ratio']:>6.0%}")

    # ── 达标筛选 ──
    print("\n" + "=" * 108)
    print("★ 达标组合 (回撤 ≤10% 且 保证金 ≤ 本金)")
    print("=" * 108)
    ok = [r for r in results if r["max_dd"] >= -0.10 and r["margin_ratio"] <= 1.0]
    ok.sort(key=lambda r: -r["cagr"])
    if ok:
        print(f"{'资金':>8} {'波动':>6} {'品种池':<18} {'年化':>8} {'夏普':>7} "
              f"{'回撤':>9} {'保证金':>10} {'占本金':>7}")
        for r in ok[:15]:
            print(f"{r['capital']:>8,} {r['target_vol']:>5.0%} {r['pool']:<18} "
                  f"{r['cagr']:>7.2%} {r['sharpe']:>7.2f} {r['max_dd']:>8.2%} "
                  f"{r['median_margin']:>10,.0f} {r['margin_ratio']:>6.0%}")
    else:
        print("  ❌ 无达标组合")
        # 放宽: 只看回撤达标
        ok2 = [r for r in results if r["max_dd"] >= -0.10]
        ok2.sort(key=lambda r: -r["cagr"])
        print(f"\n  仅回撤达标 (不限保证金): {len(ok2)} 个, 前 5:")
        for r in ok2[:5]:
            print(f"    {r['capital']:>8,} 波动{r['target_vol']:.0%} {r['pool']:<18} "
                  f"年化 {r['cagr']:+.2%} 回撤 {r['max_dd']:.2%} "
                  f"保证金占 {r['margin_ratio']:.0%}")

    out = {"results": [{k: v for k, v in r.items()
                        if k not in ("daily", "stems")} for r in results],
           "note": "含保证金约束的品种筛选 + 真实回测"}
    (ROOT / "reports/pattern_events/margin_constrained.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/margin_constrained.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

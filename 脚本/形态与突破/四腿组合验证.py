"""新股票腿 + 期货腿 + ETF腿 —— 组合层最终验证。

> 2026-12-11 ｜ 承接 `股票腿增厚验证.py`。

## 已验证的新股票腿

    低波0.75 + 动量0.50 (S15 的改进版):
        年化 8.96%  波动 14.80%  夏普 0.61  回撤 -41.08%
        beta 0.368 (基线 0.193)  **alpha +7.43%** (基线 +5.84%)
        随机对照 100% 分位 ✅  剔除最好年 +8.23% ✅
        周边 25 个配置 alpha 全为正 ✅

**beta 翻倍** 是关键 —— 它在牛市不再像基线那样完全跑输。

## 组合层要回答的问题

    把新股票腿放进三腿组合, 组合的年化/回撤比能否突破 4.13?

注意: 股票腿的回撤 -41% 远深于期货腿的 -8%, 所以
**它在组合里的权重必须很小**, 否则拖垮整体回撤。
这正是"股票腿只占 10-20%"的原因。

## 输出

    reports/pattern_events/combo_final.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

TRADING_DAYS = 244


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def stock_leg(kind: str, px, fac, lu, ld, dr, tv=0.15, k=20):
    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)
    sc = (zl + 0.25 * zm) if kind == "S15" else (0.75 * zl + 0.50 * zm)
    r = build_constrained_backtest(px, sc, fac, "combined", k, "M",
                                   tv, 3.0, True, lu, ld)
    # ⚠️ daily_ret 是 numpy 数组, 必须自己带上日期索引才能与其它腿对齐
    return pd.Series(r["daily_ret"], index=px.index[:len(r["daily_ret"])])


def futures_leg(stems, tv=0.12, start="2019-01-01"):
    """期货腿日收益 (带真实日期索引)。

    ⚠️ `run_pool` 返回的 daily 是 numpy 数组且**已按 start 截断**,
       不能直接对齐到全样本的 px 索引 —— 必须自己重跑一遍拿到日期。
    """
    import numpy as np
    from quantlab.futures.futures_backtest import Portfolio
    from quantlab.futures.futures_signals import SignalEngine
    from quantlab.patterns.futures_volume_integration import build_weighted_signal

    eng = SignalEngine(universe_filter=stems)
    eng.ret = np.log(eng.close).diff()
    for a in ("volume", "roll_yield", "term_slope", "basis_rate",
              "carry_daily", "carry_event"):
        setattr(eng, a, getattr(eng, a).reindex(index=eng.close.index,
                                              columns=eng.close.columns))
    if start:
        idx = eng.close.index >= start
        eng.close = eng.close.loc[idx]
        eng.ret = np.log(eng.close).diff()
        for a in ("volume", "roll_yield", "term_slope", "basis_rate",
                  "carry_daily", "carry_event"):
            setattr(eng, a, getattr(eng, a).reindex(
                index=eng.close.index, columns=eng.close.columns))
    sigs = build_weighted_signal(eng, eng.build_all(), vol_adj=True, vol_quant=0.85)
    pf = Portfolio(eng, target_vol=tv, rebalance="D", cost_bps=3.0)
    res = pf.run(sigs)
    net = res["net"].dropna()
    return net, None


def etf_leg():
    from 期货四腿组合 import load_etf_leg
    return load_etf_leg()


def metrics(d: pd.Series, label: str) -> dict:
    d = d.dropna()
    if len(d) < 200:
        return {}
    nav = (1 + d).cumprod()
    dd = nav / nav.cummax() - 1.0
    cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(d)) - 1)
    vol = float(d.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return {"label": label, "n": len(d), "cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()),
            "ret_per_dd": cagr / abs(dd.min()) if dd.min() < 0 else float("nan"),
            "daily": d}


def main() -> int:
    print("加载数据 ...", flush=True)
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()

    print("生成股票腿 ...", flush=True)
    s15 = stock_leg("S15", px, fac, lu, ld, dr)
    snew = stock_leg("NEW", px, fac, lu, ld, dr)

    print("生成期货腿 ...", flush=True)
    import polars as pl
    from quantlab.patterns.futures_smallcap_screen import build_adv, load_liquidity
    from quantlab.patterns.可负担组合测算 import affordable_set
    from 低保证金品种池测算 import load_prices
    adv = build_adv(load_liquidity())
    pxs = load_prices()
    comm = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    aff, _ = affordable_set(comm, pxs, 150_000, 0.12, 10)
    fut, _ = futures_leg(aff, 0.12, "2019-01-01")
    assert isinstance(fut, pd.Series), type(fut)

    print("生成 ETF 腿 ...", flush=True)
    etf = etf_leg()

    # ── 三腿相关性 ──
    common = s15.index.intersection(fut.index).intersection(etf.index)
    print(f"\n=== 同期 {len(common)} 天 ({common[0].date()} ~ {common[-1].date()}) ===")
    print(f"  股票腿(基线) vs 期货腿: {s15[common].corr(fut[common]):+.4f}")
    print(f"  股票腿(新)   vs 期货腿: {snew[common].corr(fut[common]):+.4f}")
    print(f"  ETF腿        vs 期货腿: {etf[common].corr(fut[common]):+.4f}")
    print(f"  ETF腿        vs 股票腿: {etf[common].corr(s15[common]):+.4f}")

    print("\n" + "=" * 96)
    print("★ 组合层: 股票腿权重 × 期货权重 (其余给 ETF)")
    print("=" * 96)
    print(f"{'股票':>5} {'期货':>5} {'ETF':>5} {'年化':>8} {'波动':>7} "
          f"{'夏普':>7} {'回撤':>8} {'年化/回撤':>9} {'达标':>6}")

    results = []
    for w_s in (0.0, 0.05, 0.10, 0.15, 0.20):
        for w_f in (0.5, 0.6, 0.7, 0.8):
            w_e = 1.0 - w_s - w_f
            if w_e < 0 or w_f + w_s > 1:
                continue
            blend = (snew[common] * w_s + fut[common] * w_f
                     + etf[common] * w_e)
            m = metrics(blend, "combo")
            if not m:
                continue
            ok = "✅" if (m["cagr"] >= 0.40 and m["max_dd"] >= -0.10) else ""
            print(f"{w_s:>5.0%} {w_f:>5.0%} {w_e:>5.0%} {m['cagr']:>7.2%} "
                  f"{m['vol']:>6.2%} {m['sharpe']:>7.2f} {m['max_dd']:>7.2%} "
                  f"{m['ret_per_dd']:>9.2f} {ok:>6}")
            m["w_stock"] = w_s
            m["w_fut"] = w_f
            m["w_etf"] = w_e
            results.append(m)

    # ── 与旧股票腿对比 ──
    print("\n" + "=" * 96)
    print("★ 新旧股票腿在相同组合权重下的对比 (股票10%+期货70%+ETF20%)")
    print("=" * 96)
    for name, sleg in (("S15基线", s15), ("新候选", snew)):
        blend = sleg[common] * 0.10 + fut[common] * 0.70 + etf[common] * 0.20
        m = metrics(blend, name)
        print(f"  {name:<10} 年化 {m['cagr']:+.2%}  波动 {m['vol']:.2%}  "
              f"夏普 {m['sharpe']:.2f}  回撤 {m['max_dd']:.2%}  "
              f"年化/回撤 {m['ret_per_dd']:.2f}")

    ok = [r for r in results if r["cagr"] >= 0.40 and r["max_dd"] >= -0.10]
    print("\n" + "=" * 96)
    print("★ 达标组合 (年化 ≥40% 且 回撤 ≤10%)")
    print("=" * 96)
    if ok:
        for r in sorted(ok, key=lambda x: -x["ret_per_dd"])[:10]:
            print(f"  股票{r['w_stock']:.0%}+期货{r['w_fut']:.0%}+ETF{r['w_etf']:.0%}: "
                  f"年化 {r['cagr']:+.2%}  回撤 {r['max_dd']:.2%}  "
                  f"夏普 {r['sharpe']:.2f}  比 {r['ret_per_dd']:.2f}")
    else:
        print("  ❌ 无达标组合")
        feas = [r for r in results if r["max_dd"] >= -0.10]
        if feas:
            b = max(feas, key=lambda x: x["cagr"])
            print(f"  回撤≤10% 里年化最高: 股票{b['w_stock']:.0%}+期货{b['w_fut']:.0%}"
                  f"+ETF{b['w_etf']:.0%} → 年化 {b['cagr']:+.2%} 回撤 {b['max_dd']:.2%} "
                  f"比 {b['ret_per_dd']:.2f}")
        else:
            b = min(results, key=lambda x: abs(x["max_dd"]))
            print(f"  最接近: 股票{b['w_stock']:.0%}+期货{b['w_fut']:.0%}"
                  f"+ETF{b['w_etf']:.0%} → 年化 {b['cagr']:+.2%} 回撤 {b['max_dd']:.2%}")

    out = {"results": [{k: v for k, v in r.items() if k != "daily"}
                       for r in results],
           "note": "新股票腿(低波0.75+动量0.50) 三腿组合, 同期 2019+"}
    (ROOT / "reports/pattern_events/combo_final.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/combo_final.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

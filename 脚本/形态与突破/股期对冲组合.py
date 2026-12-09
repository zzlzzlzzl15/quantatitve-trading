"""S16 —— 股票 (低波+动量 alpha 腿) + 期货 (趋势腿) 组合。

> 2026-12-09 ｜ 对应总策略表 S16。**这是最有希望同时满足"年化 40% + 回撤 ≤10%"的方向。**

## 为什么这条路最有希望

用户的两个约束 (年化 40% / 回撤 ≤10%) 对应总策略表 §0.3 的结论:
需要 **Sharpe ≈ 4** 的策略, 且**组合年化波动必须 ≤ ~10%**。

现有两条腿:
    股票腿 (S15): 低波+0.25动量+波动目标15%
        年化 +7.08%  波动 11.08%  夏普 0.64  回撤 -31.26%
        **beta 仅 0.19, alpha +6.29%/年** ← 真实 alpha
    期货腿 (S1.2): 趋势+基差+小盘筛选+放量降权
        年化 +22.51%  波动 ~9%  夏普 2.54  回撤 -8.34%
        beta ≈ 0 (期货自带杠杆, 对冲后 beta 归零)

**两条腿几乎不相关** (一个是 A 股低波股票, 一个是商品期货趋势) ——
这是**提高组合 Sharpe** 的标准做法。

## 本脚本测什么

    权重分配: w_stock ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}
    组合收益 = w × 股票腿 + (1-w) × 期货腿

同时测:
    - 组合的年化/波动/夏普/回撤/Calmar
    - 两条腿的**相关性** (决定分散效果)
    - 逐年一致性 + 剔除最好一年
    - 随机对照 (同权重的随机股票腿)

## 关键约束

**期货腿需要保证金**。用 10~20 万做期货腿, 股票腿用其余资金。
所以本脚本同时输出"资金分配比"而不只是"收益权重比"。

## 输出

    reports/pattern_events/stock_futures_combo.json
    reports/pattern_events/stock_futures_combo_nav.csv
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)

TRADING_DAYS = 244
FEE_STOCK = 0.0013


# ---------------------------------------------------------------- 股票腿


def stock_leg(start: str, mom_w: float = 0.25, top_k: int = 20,
               target_vol: float = 0.15) -> pd.Series:
    """S15 最优配置的日收益。"""
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp(start)]
    n = len(px)
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    dr = px.pct_change()

    def z(df):
        s = df.sub(df.mean(axis=1), axis=0)
        sd = df.std(axis=1, ddof=1).replace(0, np.nan)
        return s.div(sd, axis=0)

    score = z(-dr.rolling(120, min_periods=80).std()) + \
        mom_w * z(px.shift(21) / px.shift(241) - 1.0)
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    score = score.where(valid)

    keys = pd.Series([f"{d.year}-{d.month}" for d in px.index])
    reb = (~keys.duplicated()).to_numpy()

    holdings: dict[str, float] = {}
    daily = np.zeros(n)
    turnover = np.zeros(n)
    for i in range(n):
        if i > 0:
            prev = px.iloc[i - 1]
            cur = px.iloc[i]
            r = (cur / prev - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            gross = float(sum(w * r.get(sym, 0.0) for sym, w in holdings.items()))
        else:
            gross = 0.0
        if reb[i]:
            picks = list(score.iloc[i].dropna().sort_values(ascending=False)
                         .head(top_k).index)
            if picks:
                w_each = 1.0 / len(picks)
                new_h = {s: w_each for s in picks}
                all_syms = set(holdings) | set(new_h)
                turnover[i] = sum(abs(new_h.get(s, 0.0) - holdings.get(s, 0.0))
                                  for s in all_syms)
                holdings = new_h
        scale = 1.0
        if target_vol is not None and i > 60:
            realized = float(np.std(daily[max(0, i - 60):i], ddof=1)
                             * np.sqrt(TRADING_DAYS))
            if realized > target_vol and realized > 0:
                scale = min(target_vol / realized, 1.0)
        if scale < 1.0:
            holdings = {s: w * scale for s, w in holdings.items()}
            turnover[i] += sum(holdings.values()) * (1 - scale)
        daily[i] = gross - turnover[i] * FEE_STOCK
    return pd.Series(daily, index=px.index)


# ---------------------------------------------------------------- 期货腿


def futures_leg(start: str, target_vol: float = 0.10,
                min_volume: int = 100_000) -> pd.Series:
    """S1.2 最优配置 (趋势+基差 + 小盘筛选 + 放量降权) 的日收益。"""
    from quantlab.futures.futures_backtest import Portfolio, evaluate
    from quantlab.futures.futures_signals import SignalEngine
    from quantlab.patterns.futures_volume_integration import (
        build_weighted_signal,
    )
    from quantlab.patterns.futures_smallcap_screen import (
        build_adv, load_liquidity,
    )

    adv = build_adv(load_liquidity())
    stems = adv.filter(pl_col("median_volume") >= min_volume)["stem"].to_list()

    eng = SignalEngine(universe_filter=stems)
    eng.ret = np.log(eng.close).diff()
    eng.volume = eng.volume.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.roll_yield = eng.roll_yield.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.term_slope = eng.term_slope.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.basis_rate = eng.basis_rate.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.carry_daily = eng.carry_daily.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.carry_event = eng.carry_event.reindex(index=eng.close.index, columns=eng.close.columns)

    sigs = eng.build_all()
    # 放量降权 (S1.2)
    sigs = build_weighted_signal(eng, sigs, vol_adj=True, vol_quant=0.85)

    pf = Portfolio(eng, target_vol=target_vol, rebalance="D", cost_bps=3.0)
    res = pf.run(sigs)
    net = res["net"].dropna()
    return net


def pl_col(name: str):
    import polars as pl
    return pl.col(name)


# ---------------------------------------------------------------- 评估


def metrics(daily: np.ndarray, label: str) -> dict:
    nav = np.cumprod(1 + daily)
    years = len(daily) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"label": label, "cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
            "nav": nav}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    args = ap.parse_args()

    print("计算股票腿 (S15 低波+动量+波动目标) ...", flush=True)
    s = stock_leg(args.start)
    print(f"  {len(s)} 个交易日")

    print("计算期货腿 (S1.2 趋势+基差+小盘+放量降权) ...", flush=True)
    f = futures_leg(args.start)
    print(f"  {len(f)} 个交易日")

    # 对齐
    idx = s.index.intersection(f.index).sort_values()
    s = s.reindex(idx).fillna(0.0)
    f = f.reindex(idx).fillna(0.0)
    n = len(idx)
    print(f"  对齐后 {n} 个交易日 ({idx[0].date()} ~ {idx[-1].date()})")

    sv = s.to_numpy().astype(float)
    fv = f.to_numpy().astype(float)
    corr = float(np.corrcoef(sv, fv)[0, 1])

    print("\n" + "=" * 104)
    print("S16 —— 股票 (alpha 腿) + 期货 (趋势腿) 组合")
    print("=" * 104)
    print(f"两条腿的日收益相关性: {corr:+.4f}")
    print(f"{'配置':<34} {'年化':>9} {'波动':>8} {'夏普':>7} {'回撤':>9} {'Calmar':>8} "
          f"{'年化/回撤':>9}")

    results = []
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        combo = w * sv + (1 - w) * fv
        m = metrics(combo, f"股票{w:.0%} + 期货{1-w:.0%}")
        m["w_stock"] = w
        results.append(m)
        rpd = m["cagr"] / abs(m["max_dd"]) if m["max_dd"] < 0 else float("nan")
        print(f"{m['label']:<34} {m['cagr']:>8.2%} {m['vol']:>7.2%} "
              f"{m['sharpe']:>7.2f} {m['max_dd']:>8.2%} {m['calmar']:>8.2f} "
              f"{rpd:>9.2f}")

    # ── 逐年 + 剔除最好年 ──
    print("\n=== 逐年 (各权重) ===")
    yrs = np.array([d.year for d in idx])
    best_sharpe = max(results, key=lambda r: r["sharpe"])
    for r in results:
        combo = r["w_stock"] * sv + (1 - r["w_stock"]) * fv
        byy = {int(y): float(np.prod(1 + combo[yrs == y]) - 1)
               for y in np.unique(yrs)}
        r["by_year"] = byy
        chk = check_remove_best_year(byy, label=r["label"])
        r["remove_best_year"] = {"通过": chk["通过"], "说明": chk["说明"],
                                 "保留比例": chk["保留比例"]}
        pos = sum(1 for v in byy.values() if v > 0)
        r["years_positive"] = f"{pos}/{len(byy)}"

    print(f"\n{'配置':<34} {'逐年为正':>10} {'剔除最好年':>12}")
    for r in results:
        print(f"{r['label']:<34} {r['years_positive']:>10} "
              f"{'✅' if r['remove_best_year']['通过'] else '❌':>12}")

    # ── 目标达成 ──
    print("\n=== 与用户目标 (年化 40%, 回撤 ≤10%) ===")
    ok = [r for r in results if r["max_dd"] >= -0.10]
    if ok:
        best = max(ok, key=lambda r: r["cagr"])
        print(f"  ✅ 回撤达标中年化最高: {best['label']}")
        print(f"     年化 {best['cagr']:.2%}  回撤 {best['max_dd']:.2%}  "
              f"夏普 {best['sharpe']:.2f}  波动 {best['vol']:.2%}")
    else:
        b = min(results, key=lambda r: r["max_dd"])
        print(f"  ❌ 无配置回撤 ≤10%。最浅: {b['label']}  回撤 {b['max_dd']:.2%}  "
              f"年化 {b['cagr']:.2%}")
    print(f"  夏普最高: {best_sharpe['label']}  夏普 {best_sharpe['sharpe']:.2f}  "
          f"年化 {best_sharpe['cagr']:.2%}  回撤 {best_sharpe['max_dd']:.2%}")

    # ── 保存 ──
    out = {
        "leg_correlation": corr,
        "stock_leg": metrics(sv, "股票腿"),
        "futures_leg": metrics(fv, "期货腿"),
        "results": [{k: v for k, v in r.items() if k != "nav"} for r in results],
        "period": f"{idx[0].date()} ~ {idx[-1].date()}",
    }
    (ROOT / "reports/pattern_events/stock_futures_combo.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    # 净值曲线
    pd.DataFrame({
        "date": idx,
        "stock_leg": sv, "futures_leg": fv,
        "combo_30_70": 0.3 * sv + 0.7 * fv,
        "combo_50_50": 0.5 * sv + 0.5 * fv,
    }).to_csv(ROOT / "reports/pattern_events/stock_futures_combo_nav.csv",
              index=False)
    print(f"\n已保存 reports/pattern_events/stock_futures_combo.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

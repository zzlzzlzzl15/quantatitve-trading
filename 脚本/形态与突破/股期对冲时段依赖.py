"""S16 的**时段依赖检验** —— 期货腿 22.51% vs 28.80% 到底哪个可信?

## 触发这个检验的原因

S16 组合回测里, 期货腿在 **2016-2026** 区间显示年化 **28.80%**,
而 S1.2 在 **2010-2026** 全区间显示 **22.51%**。差 6 个百分点。

两种解释:
  (A) 期货策略在 2016 年后**变好了** (策略演进/市场结构变化) → 用 2016+ 是合理的
  (B) 期货策略**依赖 2010-2015 那段行情** → 用 2016+ 是**挑时段**, 不可信

**判据**: 逐年看 + 剔除最好一年 + 分段稳定性。
若 2010-2015 与 2016+ 都能为正且剔除最好年后仍成立 → 倾向 (A)。
若早期为负而后期很好 → 是 (B), 不可信。

## 本脚本测什么

    1. 期货腿的逐年收益 (全区间)
    2. 分段: 2010-2015 / 2016-2026 的年化、夏普、回撤
    3. 各子区间的剔除最好年
    4. 滚动 3 年窗口的年化分布 (看稳定性)
    5. 组合腿 (股票20%+期货80%) 同样做一遍

## 输出

    reports/pattern_events/period_dependence.json
"""
from __future__ import annotations

import json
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


def metrics(daily: np.ndarray) -> dict:
    nav = np.cumprod(1 + daily)
    years = len(daily) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd}


def analyze(daily: pd.Series, label: str) -> dict:
    d = daily.to_numpy().astype(float)
    yrs = np.array([x.year for x in daily.index])
    out = {"label": label, "full": metrics(d)}

    byy = {int(y): float(np.prod(1 + d[yrs == y]) - 1) for y in np.unique(yrs)}
    out["by_year"] = byy
    out["years_positive"] = f"{sum(1 for v in byy.values() if v > 0)}/{len(byy)}"
    chk = check_remove_best_year(byy, label=label)
    out["remove_best_year"] = {"通过": chk["通过"], "说明": chk["说明"],
                               "保留比例": chk["保留比例"]}

    # 分段
    for nm, lo, hi in (("2010_2015", 2010, 2015), ("2016_2026", 2016, 2026)):
        m = (yrs >= lo) & (yrs <= hi)
        if m.sum() < 100:
            continue
        sub = d[m]
        suby = {int(y): float(np.prod(1 + sub[yrs[m] == y]) - 1)
                for y in np.unique(yrs[m])}
        c2 = check_remove_best_year(suby, label=nm)
        out[nm] = {**metrics(sub),
                   "years_positive": f"{sum(1 for v in suby.values() if v > 0)}/{len(suby)}",
                   "remove_best_year": {"通过": c2["通过"], "说明": c2["说明"]},
                   "by_year": suby}

    # 滚动 3 年窗口
    win = TRADING_DAYS * 3
    rolls = []
    for i in range(0, len(d) - win, 20):
        sub = d[i:i + win]
        nav = np.cumprod(1 + sub)
        dd = nav / np.maximum.accumulate(nav) - 1.0
        rolls.append({"cagr": float(nav[-1] ** (1 / 3) - 1),
                      "max_dd": float(dd.min())})
    if rolls:
        cs = np.array([r["cagr"] for r in rolls])
        dds = np.array([r["max_dd"] for r in rolls])
        out["rolling_3y"] = {
            "n": len(rolls),
            "cagr_mean": float(cs.mean()), "cagr_min": float(cs.min()),
            "cagr_p25": float(np.percentile(cs, 25)), "cagr_median": float(np.median(cs)),
            "pct_positive": float((cs > 0).mean()),
            "mdd_worst": float(dds.min()),
            "pct_mdd_le_10pct": float((dds >= -0.10).mean()),
        }
    return out


def main() -> int:
    from quantlab.patterns.futures_volume_integration import (
        build_weighted_signal,
    )
    from quantlab.futures.futures_backtest import Portfolio
    from quantlab.futures.futures_signals import SignalEngine
    from quantlab.patterns.futures_smallcap_screen import (
        build_adv, load_liquidity,
    )
    import polars as pl

    adv = build_adv(load_liquidity())
    stems = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    eng = SignalEngine(universe_filter=stems)
    eng.ret = np.log(eng.close).diff()
    for a in ("volume", "roll_yield", "term_slope", "basis_rate",
              "carry_daily", "carry_event"):
        setattr(eng, a, getattr(eng, a).reindex(index=eng.close.index,
                                                columns=eng.close.columns))
    sigs = build_weighted_signal(eng, eng.build_all(), vol_adj=True, vol_quant=0.85)
    pf = Portfolio(eng, target_vol=0.10, rebalance="D", cost_bps=3.0)
    fut = pf.run(sigs)["net"].dropna()

    print("期货腿分段检验:")
    print(f"{'区间':<14} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} {'逐年为正':>10} {'剔除最好年':>12}")
    fu = analyze(fut, "期货腿")
    for nm in ("full", "2010_2015", "2016_2026"):
        if nm not in fu:
            continue
        m = fu[nm]
        print(f"{nm:<14} {m['cagr']:>7.2%} {m['vol']:>6.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('years_positive','-'):>10} "
              f"{'✅' if m.get('remove_best_year',{}).get('通过') else '❌':>12}")
    print("\n期货腿逐年:")
    for y, v in sorted(fu["by_year"].items()):
        print(f"  {y}: {v:+7.2%}")
    r3 = fu.get("rolling_3y")
    if r3:
        print(f"\n滚动 3 年窗口 ({r3['n']} 个):")
        print(f"  年化 均值 {r3['cagr_mean']:+.2%}  中位 {r3['cagr_median']:+.2%}  "
              f"最差 {r3['cagr_min']:+.2%}")
        print(f"  为正概率 {r3['pct_positive']:.0%}   "
              f"回撤≤10% 的窗口 {r3['pct_mdd_le_10pct']:.0%}")

    # 组合腿
    print("\n" + "=" * 84)
    print("组合腿 (股票20% + 期货80%) 同样检验")
    print("=" * 84)
    import importlib
    mod = importlib.import_module("quantlab.patterns.股期对冲组合")
    stock = mod.stock_leg("2016-01-01")
    idx = stock.index.intersection(fut.index).sort_values()
    combo = (0.2 * stock.reindex(idx).fillna(0.0) +
             0.8 * fut.reindex(idx).fillna(0.0))
    cb = analyze(combo, "股票20+期货80")
    print(f"{'区间':<14} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} {'逐年为正':>10}")
    for nm in ("full", "2010_2015", "2016_2026"):
        if nm not in cb:
            continue
        m = cb[nm]
        print(f"{nm:<14} {m['cagr']:>7.2%} {m['vol']:>6.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('years_positive','-'):>10}")
    print("\n组合腿逐年:")
    for y, v in sorted(cb["by_year"].items()):
        print(f"  {y}: {v:+7.2%}")

    out = {"futures_leg": fu, "combo_20_80": cb}
    (ROOT / "reports/pattern_events/period_dependence.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/period_dependence.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""S15 修正版 —— 低波+动量组合, **带涨跌停成交约束**。

> 2026-12-09 ｜ 用户指出涨停买不进 / 跌停卖不出, 原版没处理 (或处理反了)。

## 原版 (`低波组合波动目标.py` / `低波动量组合.py`) 的问题

  1. `低波组合波动目标.py` 的卖出逻辑用了 `limit_lu` (涨停) 判定"不能卖" ——
     **方向反了**。涨停不影响卖出, 跌停才影响。
  2. `低波组合对照.py` 与 `低波动量组合.py` **完全没处理涨跌停** ——
     涨停股被当作可买入, 跌停股被当作可卖出。
  3. S16 的股票腿 (沿用同样的逻辑) 也继承这些问题。

## 本脚本

用 `股票成交约束.py` 的 `build_constrained_backtest` 重跑, 并与原版对比:
    - 涨停跳过的次数
    - 跌停顺延的次数
    - 指标差异 (年化/夏普/回撤)

## 输出

    reports/pattern_events/lowvol_constraint.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

TRADING_DAYS = 244


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    s = df.sub(df.mean(axis=1), axis=0)
    sd = df.std(axis=1, ddof=1).replace(0, np.nan)
    return s.div(sd, axis=0)


def main() -> int:
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide, dates, inst = obj["wide"], obj["dates"], obj["inst"]
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp("2016-01-01")]
    n = len(px)
    yrs = np.array([d.year for d in px.index])
    print(f"{n} 个交易日 ({px.index[0].date()} ~ {px.index[-1].date()}), "
          f"{px.shape[1]} 只")

    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    dr = px.pct_change()
    z_lowvol = zscore_rows(-dr.rolling(120, min_periods=80).std())
    z_mom = zscore_rows(px.shift(21) / px.shift(241) - 1.0)

    lu, ld = limit_flags_wide(wide, px.index)
    print(f"涨停标记: {int(lu.to_numpy().sum())} 个 (占 {lu.to_numpy().mean():.4%})")
    print(f"跌停标记: {int(ld.to_numpy().sum())} 个 (占 {ld.to_numpy().mean():.4%})")

    # 等权全市场基准
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    r_all = px.pct_change().replace([np.inf, -np.inf], np.nan).to_numpy()
    ew = np.zeros(n)
    for i in range(n):
        m = valid.iloc[i].to_numpy() & np.isfinite(r_all[i])
        if m.sum():
            ew[i] = float(np.nanmean(r_all[i][m]))
    ew_nav = np.cumprod(1 + ew)
    ew_cagr = ew_nav[-1] ** (244 / n) - 1
    ew_vol = float(np.std(ew, ddof=1) * np.sqrt(244))
    ew_dd = float(np.min(ew_nav / np.maximum.accumulate(ew_nav) - 1))
    print(f"\n等权全市场基准: 年化 {ew_cagr:+.2%} 波动 {ew_vol:.2%} "
          f"夏普 {ew_cagr/ew_vol:.2f} 回撤 {ew_dd:.2%}")

    print("\n" + "=" * 100)
    print("S15 修正版 —— 带涨跌停约束")
    print("=" * 100)
    print(f"{'配置':<38} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} "
          f"{'涨停跳过':>9} {'跌停顺延':>9}")

    results = []
    for mom_w in (0.0, 0.25, 0.5):
        for tv in (0.15, None):
            score = z_lowvol + mom_w * z_mom
            r = build_constrained_backtest(
                px, score, fac, "combined", 20, "M", tv, 3.0, True, lu, ld)
            label = f"低波+{mom_w:.2f}×12-1月动量 {'波动目标15%' if tv else '无风控'}"
            # alpha
            var_b = float(np.var(ew, ddof=1))
            beta = float(np.cov(r["daily_ret"], ew, ddof=1)[0, 1] / var_b)
            alpha = float(np.mean(r["daily_ret"]) - beta * np.mean(ew)) * 244
            rr = np.zeros(n)
            rr[1:] = r["navs"][1:] / r["navs"][:-1] - 1.0
            byy = {int(y): float(np.prod(1 + rr[yrs == y]) - 1)
                   for y in np.unique(yrs)}
            r.update({"label": label, "mom_w": mom_w, "target_vol": tv,
                      "beta": beta, "alpha_annual": alpha, "by_year": byy,
                      "years_positive": f"{sum(1 for v in byy.values() if v > 0)}/{len(byy)}"})
            results.append(r)
            print(f"{label:<38} {r['cagr']:>7.2%} {r['vol']:>6.2%} "
                  f"{r['sharpe']:>7.2f} {r['max_dd']:>7.2%} "
                  f"{r['n_buy_blocked']:>9} {r['n_sell_blocked']:>9}")

    # ── 与原版对比 ──
    print("\n" + "=" * 100)
    print("与原版 (无涨跌停约束) 对比")
    print("=" * 100)
    prev = {
        "低波+0.00×12-1月动量 波动目标15%": dict(cagr=0.0573, vol=0.1108, sharpe=0.52, max_dd=-0.2412),
        "低波+0.25×12-1月动量 波动目标15%": dict(cagr=0.0708, vol=0.1108, sharpe=0.64, max_dd=-0.3126),
        "低波+0.50×12-1月动量 波动目标15%": dict(cagr=0.0465, vol=0.1283, sharpe=0.36, max_dd=-0.3344),
    }
    print(f"{'配置':<38} {'原版年化':>9} {'修正年化':>9} {'差异':>8} | "
          f"{'原版回撤':>9} {'修正回撤':>9} {'差异':>8}")
    for r in results:
        p = prev.get(r["label"])
        if not p:
            continue
        d_cagr = r["cagr"] - p["cagr"]
        d_dd = r["max_dd"] - p["max_dd"]
        print(f"{r['label']:<38} {p['cagr']:>8.2%} {r['cagr']:>8.2%} "
              f"{d_cagr:>+7.2%} | {p['max_dd']:>8.2%} {r['max_dd']:>8.2%} "
              f"{d_dd:>+7.2%}")

    out = {"results": [{k: v for k, v in r.items() if k not in ("navs", "daily_ret")}
                       for r in results],
           "benchmark_等权全市场": {"cagr": ew_cagr, "vol": ew_vol,
                                   "max_dd": ew_dd},
           "limit_flags": {"涨停数": int(lu.to_numpy().sum()),
                           "跌停数": int(ld.to_numpy().sum())}}
    (ROOT / "reports/pattern_events/lowvol_constraint.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/lowvol_constraint.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

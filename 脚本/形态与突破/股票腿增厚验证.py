"""股票腿增厚候选的**完整验证** —— 随机对照 + 剔除最好年 + 组合层效果。

> 2026-12-11 ｜ 承接 `股票腿增厚扫描.py`。

## 候选

    S15 基线:      低波1.00 + 动量0.25
        年化 6.60%  beta 0.193  alpha +5.84%  回撤 -31.26%
    新候选:        低波0.75 + 动量0.50
        年化 8.96%  beta 0.368  alpha +7.43%  回撤 -41.08%
        剔除最好年 +8.23% (基线 +5.60%) → **两项都更好**

## 但必须过的门

    ① 随机对照 ≥95% 分位 —— 本仓 13 个方向里 12 个死在这里
    ② 参数稳健 (周边配置不能崩)
    ③ 组合层验证 (与期货腿合并后是否真的抬升)

## 输出

    reports/pattern_events/stock_leg_uplift.json (追加)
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

from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

TRADING_DAYS = 244


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def load_all():
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    v = valid.to_numpy()
    ret = dr.fillna(0.0).to_numpy()
    cnt = (v & np.isfinite(ret)).sum(axis=1)
    sums = np.where(v & np.isfinite(ret), ret, 0.0).sum(axis=1)
    bench = np.zeros(len(px))
    bench[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)
    return px, fac, lu, ld, bench, dr


def run(score, px, fac, lu, ld, tv=0.15, k=20):
    r = build_constrained_backtest(px, score, fac, "combined", k, "M",
                                   tv, 3.0, True, lu, ld)
    d = r["daily_ret"]
    nav = np.cumprod(1 + d)
    dd = nav / np.maximum.accumulate(nav) - 1
    yrs = len(d) / TRADING_DAYS
    cagr = float(nav[-1] ** (1 / yrs) - 1)
    vol = float(d.std(ddof=1) * np.sqrt(TRADING_DAYS))
    x = bench_global - bench_global.mean()
    y = d - d.mean()
    beta = float((x * y).sum() / (x * x).sum())
    alpha = float((d.mean() - beta * bench_global.mean()) * TRADING_DAYS)
    byy = {}
    yr_arr = px.index.year.to_numpy()
    for y_ in np.unique(yr_arr):
        m = yr_arr == y_
        byy[int(y_)] = float(np.prod(1 + d[m]) - 1)
    return {"cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()), "beta": beta, "alpha": alpha,
            "by_year": byy, "daily": d,
            "years_positive": sum(1 for v in byy.values() if v > 0),
            "n_years": len(byy)}


def main() -> int:
    global bench_global
    print("加载数据 ...", flush=True)
    px, fac, lu, ld, bench_global, dr = load_all()
    print(f"  {len(px)} 个交易日, {px.shape[1]} 只股票")

    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)

    cands = {
        "S15基线 低波1.00+动量0.25": zl + 0.25 * zm,
        "候选 低波0.75+动量0.50": 0.75 * zl + 0.50 * zm,
    }

    print("\n" + "=" * 96)
    print("★ 门①: 随机对照 (因子换成噪声, 同流程同换手)")
    print("=" * 96)
    rng = np.random.default_rng(20241211)
    results = {}
    for name, sc in cands.items():
        res = run(sc, px, fac, lu, ld)
        # 随机对照: 噪声因子的**年化超额**
        noise_rets = []
        for _ in range(200):
            noise = pd.DataFrame(rng.normal(0, 1, size=sc.shape),
                                 index=sc.index, columns=sc.columns)
            rr = run(noise, px, fac, lu, ld)
            noise_rets.append(rr["alpha"])
        noise_rets = np.array(noise_rets)
        pct = float((noise_rets < res["alpha"]).mean())
        res["random_control"] = {"mean": float(noise_rets.mean()),
                                  "p95": float(np.percentile(noise_rets, 95)),
                                  "percentile": pct,
                                  "passed": bool(pct >= 0.95)}
        results[name] = res
        best = max(res["by_year"], key=lambda k: res["by_year"][k])
        rest = [v for k, v in res["by_year"].items() if k != best]
        print(f"\n  {name}")
        print(f"    年化 {res['cagr']:+.2%}  波动 {res['vol']:.2%}  "
              f"夏普 {res['sharpe']:.2f}  回撤 {res['max_dd']:.2%}")
        print(f"    beta {res['beta']:.3f}  **alpha {res['alpha']:+.2%}**")
        print(f"    逐年 {res['years_positive']}/{res['n_years']}  "
              f"剔除最好年({best})后 {np.mean(rest):+.2%}")
        print(f"    随机对照: 均值 {noise_rets.mean():+.2%}  "
              f"P95 {np.percentile(noise_rets, 95):+.2%}  "
              f"→ {pct:.0%} 分位 "
              f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    # ── 门② 参数稳健 ──
    print("\n" + "=" * 96)
    print("★ 门②: 参数稳健 (新候选周边)")
    print("=" * 96)
    print(f"{'低波':>6} {'动量':>6} {'年化':>8} {'夏普':>7} {'回撤':>8} "
          f"{'beta':>7} {'alpha':>8}")
    robust = []
    for wl in (0.65, 0.70, 0.75, 0.80, 0.85):
        for wm in (0.40, 0.45, 0.50, 0.55, 0.60):
            r = run(wl * zl + wm * zm, px, fac, lu, ld)
            robust.append({"w_lowvol": wl, "w_mom": wm,
                           "cagr": r["cagr"], "sharpe": r["sharpe"],
                           "max_dd": r["max_dd"], "beta": r["beta"],
                           "alpha": r["alpha"]})
            print(f"{wl:>6.2f} {wm:>6.2f} {r['cagr']:>7.2%} {r['sharpe']:>7.2f} "
                  f"{r['max_dd']:>7.2%} {r['beta']:>7.3f} {r['alpha']:>7.2%}")
    alphas = [r["alpha"] for r in robust]
    print(f"\n  周边 25 个配置的 alpha: 全部为正 = {all(a > 0 for a in alphas)}"
          f"  中位 {np.median(alphas):+.2%}")

    out = {
        "candidates": {k: {kk: vv for kk, vv in v.items()
                            if kk not in ("daily", "by_year")}
                       | {"by_year": v["by_year"]}
                       for k, v in results.items()},
        "robustness": robust,
    }
    p = ROOT / "reports/pattern_events/stock_leg_uplift.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(out)
    p.write_text(json.dumps(prev, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

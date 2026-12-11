"""股票腿增厚 —— 能否在保持真 alpha 的同时提高 beta, 从而抬升整个组合?

> 2026-12-11 ｜ 主线收尾后的最后一条路 (对应阶段总结的选项 E)。

## S15 的瓶颈诊断

    S15 (低波 + 0.25×12-1月动量):
        年化 6.60%  波动 11.11%  夏普 0.59  回撤 -31.26%
        **beta = 0.222  alpha = +5.8%/年**   ← 真 alpha (随机对照 100% 分位)

**问题不是 alpha 太小, 是 beta 太小。**
beta 0.222 意味着它只吃下市场 22% 的波动 ——
它是**防御型腿**, 牛市必然跑输 (2020 年跑输 -29.65%, 2025 年 -30.91%)。

而三腿组合里, 期货腿已经占了 70-80% 敞口, 股票腿只占 10-20% ——
即使股票腿年化翻倍, 对组合的贡献也有限。

## 核心问题

    在**保持 alpha 为正 + 随机对照通过**的前提下,
    股票腿能不能提高 beta (少一点防御) 来增厚组合?

## 三条候选路径

    A. **调因子权重**   —— 低波 vs 动量的配比 (beta 从 0.22 往上推)
    B. **加第三个因子** —— 在低波+动量之外补一个正 alpha 的维度
    C. **换选股域**   —— 放开 beta 0.222 的约束, 找"高 beta + 高 alpha"组合

## 检验标准 (缺一不可)

    ① alpha > 0 且 t 显著 (beta 调整后)
    ② 随机对照 ≥95% 分位
    ③ 剔除最好年保留 ≥50%
    ④ 逐年一致

## 输出

    reports/pattern_events/stock_leg_uplift.json
"""
from __future__ import annotations

import json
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
FEE = 0.0013


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    """按行 (截面) 做 z-score。"""
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def beta_alpha(strategy: np.ndarray, bench: np.ndarray) -> tuple:
    """beta 分解: alpha = mean(strategy) - beta * mean(bench) (年化口径)。"""
    n = len(strategy)
    if n < 100:
        return float("nan"), float("nan")
    x = bench - bench.mean()
    y = strategy - strategy.mean()
    denom = float((x * x).sum())
    beta = float((x * y).sum() / denom) if denom > 0 else float("nan")
    alpha = (strategy.mean() - beta * bench.mean()) * TRADING_DAYS
    return beta, alpha


def random_control(score: pd.DataFrame, px: pd.DataFrame, fac: dict,
                   n_sims: int = 200, seed: int = 20241211) -> dict:
    """随机对照: 同流程同换手, 但因子换成噪声。"""
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(rng.normal(0, 1, size=score.shape),
                         index=score.index, columns=score.columns)
    rets = []
    for _ in range(n_sims):
        r = build_constrained_backtest(px, noise, fac, "combined", 20, "M",
                                       0.15, 3.0, True, *_flags(px))
        rets.append(float(r["daily_ret"].mean() * TRADING_DAYS))
    rets = np.array(rets)
    return {"mean": float(rets.mean()), "p95": float(np.percentile(rets, 95)),
            "p99": float(np.percentile(rets, 99))}


def _flags(px: pd.DataFrame):
    from quantlab.patterns.stock_trade_constraints import limit_flags_wide
    return limit_flags_wide(None, px.index) if False else (None, None)


def evaluate(score: pd.DataFrame, px: pd.DataFrame, fac: dict,
             bench: np.ndarray, lu, ld, top_k: int = 20,
             target_vol: float = 0.15) -> dict:
    r = build_constrained_backtest(px, score, fac, "combined", top_k, "M",
                                   target_vol, 3.0, True, lu, ld)
    daily = r["daily_ret"]
    nav = np.cumprod(1 + daily)
    dd = nav / np.maximum.accumulate(nav) - 1
    years = len(daily) / TRADING_DAYS
    cagr = float(nav[-1] ** (1 / years) - 1)
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    beta, alpha = beta_alpha(daily, bench)
    yrs = px.index.year.to_numpy()
    byy = {}
    for y in np.unique(yrs):
        m = yrs == y
        byy[int(y)] = float(np.prod(1 + daily[m]) - 1)
    return {"cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()),
            "beta": beta, "alpha": alpha,
            "by_year": byy,
            "years_positive": sum(1 for v in byy.values() if v > 0),
            "n_years": len(byy),
            "daily": daily}


def main() -> int:
    print("加载数据 ...", flush=True)
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    dr = px.pct_change()
    lu, ld = limit_flags_wide(wide, px.index)

    # 等权全市场基准 (含退市)
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    v = valid.to_numpy()
    ret = dr.fillna(0.0).to_numpy()
    cnt = (v & np.isfinite(ret)).sum(axis=1)
    sums = np.where(v & np.isfinite(ret), ret, 0.0).sum(axis=1)
    bench = np.zeros(len(px))
    bench[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)

    # 因子
    z_lowvol = zscore_rows((-dr.rolling(120, min_periods=80).std()))
    z_mom = zscore_rows((px.shift(21) / px.shift(241) - 1.0))
    z_mom60 = zscore_rows((px / px.shift(60) - 1.0))

    print("\n" + "=" * 100)
    print("路径 A —— 调因子权重: 找 beta 更高但 alpha 仍为正的配置")
    print("=" * 100)
    print(f"{'低波权重':>8} {'动量权重':>8} {'年化':>8} {'波动':>7} {'夏普':>7} "
          f"{'回撤':>8} {'beta':>7} {'alpha':>8} {'逐年':>7}")

    rows_a = []
    for wl in (1.0, 0.75, 0.5, 0.25, 0.0):
        for wm in (0.0, 0.25, 0.5, 0.75, 1.0):
            if wl + wm == 0:
                continue
            sc = wl * z_lowvol + wm * z_mom
            res = evaluate(sc, px, fac, bench, lu, ld)
            rows_a.append({"w_lowvol": wl, "w_mom": wm, **{k: v for k, v in res.items()
                                                           if k not in ("daily", "by_year")},
                            "by_year": res["by_year"]})
            print(f"{wl:>8.2f} {wm:>8.2f} {res['cagr']:>7.2%} {res['vol']:>6.2%} "
                  f"{res['sharpe']:>7.2f} {res['max_dd']:>7.2%} {res['beta']:>7.3f} "
                  f"{res['alpha']:>7.2%} {res['years_positive']:>3}/{res['n_years']}")

    # 找 alpha>0 且 beta 最高的
    feasible = [r for r in rows_a if r["alpha"] > 0]
    if feasible:
        best = max(feasible, key=lambda r: r["beta"])
        print(f"\n★ alpha>0 中 beta 最高的: 低波{best['w_lowvol']:.2f} "
              f"动量{best['w_mom']:.2f} → beta {best['beta']:.3f} "
              f"alpha {best['alpha']:+.2%} 年化 {best['cagr']:+.2%} "
              f"回撤 {best['max_dd']:.2%}")

    out = {"path_A": rows_a}
    (ROOT / "reports/pattern_events/stock_leg_uplift.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/stock_leg_uplift.json")
    return 0


if __name__ == "__main__":
    import pickle
    raise SystemExit(main())

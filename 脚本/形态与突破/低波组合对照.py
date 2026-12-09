"""S15 对照检验 —— 低波组合的超额是**真实 alpha** 还是 beta?

## 问题

S15 初测结果 (best): `lowvol120 M top20 + 波动目标15%`
    年化 +5.28%  波动 11.06%  夏普 0.48  回撤 -24.78%
基准 (沪深300 买持): 夏普 0.27

夏普更高。但**低波股天然就是低 beta 股**, 所以夏普更高可能只是
"承担了更少的风险", 而非"选股更准"。

## 三个对照

  1. **等权全市场基准**: 用**全部**符合过滤条件的股票等权持有,
     与 top-K 低波组合对比。
     → 若低波组合显著跑赢等权全市场, 才是选股 alpha。

  2. **随机选股对照**: 从同一有效池里**随机**取 K 只, 走完全相同的
     调仓/波动目标/成本流程。
     → 若随机对照也有同样的夏普, 说明是"低波暴露"而非"选股"。

  3. **beta 分解**: alpha = mean(策略) - beta * mean(基准)
     → 直接把 alpha 从 beta 里剥出来。

## 输出

    reports/pattern_events/lowvol_vt_control.json
"""
from __future__ import annotations

import argparse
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
FEE = 0.0013


def t_stat(x: np.ndarray) -> float:
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / len(x) ** 0.5))


def build(px, fac, factor_name, top_k, hold, target_vol, min_price=3.0,
          exclude_bj=True, rng=None, random_pick=False):
    """通用回测。random_pick=True 时改为随机选股 (对照组)。"""
    dates = px.index
    n = len(dates)
    score = fac[factor_name].copy()

    if hold == "W":
        reb = np.array([d.weekday() == 0 for d in dates])
    else:
        keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
        reb = (~keys.duplicated()).to_numpy()

    valid = (px >= min_price) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7)
    if exclude_bj:
        valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    score = score.where(valid)

    holdings: dict[str, float] = {}
    daily_ret = np.zeros(n)
    turnover = np.zeros(n)
    nav = 1.0
    navs = np.ones(n)
    peak = 1.0

    for i in range(n):
        if i > 0:
            prev = px.iloc[i - 1]
            cur = px.iloc[i]
            r = (cur / prev - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            gross = float(sum(w * r.get(sym, 0.0) for sym, w in holdings.items()))
        else:
            gross = 0.0

        if reb[i]:
            row = score.iloc[i].dropna()
            if random_pick and rng is not None:
                idxs = rng.choice(len(row), size=min(top_k, len(row)), replace=False)
                picks = list(row.index[idxs])
            else:
                picks = list(row.sort_values(ascending=False).head(top_k).index)
            if picks:
                w_each = 1.0 / len(picks)
                new_h = {s: w_each for s in picks}
                all_syms = set(holdings) | set(new_h)
                turnover[i] = sum(abs(new_h.get(s, 0.0) - holdings.get(s, 0.0))
                                  for s in all_syms)
                holdings = new_h

        scale = 1.0
        if target_vol is not None and i > 60:
            realized = float(np.std(daily_ret[max(0, i - 60):i], ddof=1)
                             * np.sqrt(TRADING_DAYS))
            if realized > target_vol and realized > 0:
                scale = min(target_vol / realized, 1.0)
        if scale < 1.0:
            holdings = {s: w * scale for s, w in holdings.items()}
            turnover[i] += sum(holdings.values()) * (1 - scale)

        net = gross - turnover[i] * FEE
        daily_ret[i] = net
        nav *= (1 + net)
        navs[i] = nav
        peak = max(peak, nav)

    return {"navs": navs, "daily_ret": daily_ret,
            "ann_turnover": float(turnover.sum() / (n / TRADING_DAYS))}


def equal_weight_market(px, fac, min_price=3.0, exclude_bj=True) -> np.ndarray:
    """等权全市场 (含所有有效股) 的日收益 —— 作为"选股前"的基准。"""
    valid = (px >= min_price) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7)
    if exclude_bj:
        valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    r = px.pct_change().replace([np.inf, -np.inf], np.nan)
    n = len(px)
    daily = np.zeros(n)
    for i in range(n):
        m = valid.iloc[i].to_numpy() & np.isfinite(r.iloc[i].to_numpy())
        if m.sum() > 0:
            daily[i] = float(np.nanmean(r.to_numpy()[i][m]))
    return daily


def metrics(nav: np.ndarray, label: str) -> dict:
    r = np.zeros(len(nav))
    r[1:] = nav[1:] / nav[:-1] - 1.0
    years = len(r) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0 if nav[-1] > 0 else -1.0
    vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"label": label, "cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    import pickle
    CACHE = ROOT / "reports/stock_rotation/prepare_cache.pkl"
    with open(CACHE, "rb") as f:
        obj = pickle.load(f)
    wide, dates, inst = obj["wide"], obj["dates"], obj["inst"]
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp("2016-01-01")]
    n = len(px)
    print(f"{n} 个交易日 ({px.index[0].date()} ~ {px.index[-1].date()}), "
          f"{px.shape[1]} 只")

    # 因子 (与主脚本一致)
    amt20 = wide["amount"].rolling(20, min_periods=10).mean()
    hist_n = px.notna().cumsum()
    dr = px.pct_change()
    fac = {
        "amt20": amt20.loc[px.index],
        "hist_n": hist_n,
        "lowvol60": (-dr.rolling(60, min_periods=40).std()),
        "lowvol120": (-dr.rolling(120, min_periods=80).std()),
    }

    # ── 基准 ──
    ew = equal_weight_market(px, fac)
    ew_nav = np.cumprod(1 + ew)
    m_ew = metrics(ew_nav, "等权全市场")

    import polars as pl
    idx = pl.read_csv(ROOT / "data/akshare_cn_1d/SH000300.csv",
                      columns=["date", "close"]).with_columns(
        pl.col("date").str.to_date()).sort("date")
    idx = idx.filter(pl.col("date") >= px.index[0].date())
    idx_nav = idx["close"].to_numpy() / idx["close"].to_numpy()[0]
    m_idx = metrics(idx_nav, "沪深300买持")

    print("\n" + "=" * 96)
    print("S15 对照检验")
    print("=" * 96)
    print(f"{'':<34} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8}")
    for m in (m_ew, m_idx):
        print(f"{m['label']:<34} {m['cagr']:>7.2%} {m['vol']:>6.2%} "
              f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%}")

    # ── 策略 ──
    CFG = dict(factor_name="lowvol120", top_k=20, hold="M", target_vol=0.15)
    res = build(px, fac, random_pick=False, rng=rng, **CFG)
    m_str = metrics(res["navs"], "低波组合(真实选股)")
    print(f"{m_str['label']:<34} {m_str['cagr']:>7.2%} {m_str['vol']:>6.2%} "
          f"{m_str['sharpe']:>7.2f} {m_str['max_dd']:>7.2%}")

    # ── 对照 1: 等权全市场 ──
    ex_ew = res["daily_ret"] - ew
    print(f"\n=== 对照 1: vs 等权全市场 ===")
    print(f"  超额 (年化) {ex_ew.mean()*TRADING_DAYS:+.2%}  t={t_stat(ex_ew):+.2f}")
    # 逐年
    yrs = np.array([d.year for d in px.index])
    byy = {int(y): float(ex_ew[yrs == y].sum()) for y in np.unique(yrs)}
    pos = sum(1 for v in byy.values() if v > 0)
    chk = check_remove_best_year(byy, label="vs等权全市场")
    print(f"  逐年为正 {pos}/{len(byy)}")
    print(f"  {format_check(chk)}")

    # ── 对照 2: 随机选股 ──
    print(f"\n=== 对照 2: 随机选股 (同流程, 同换手) ===")
    sims = []
    for _ in range(args.trials):
        rr = build(px, fac, random_pick=True, rng=rng, **CFG)
        sims.append(metrics(rr["navs"], "r")["sharpe"])
    sims = np.array(sims)
    pct = float((sims < m_str["sharpe"]).mean())
    print(f"  随机选股夏普: 均值 {sims.mean():.3f}  std {sims.std():.3f}  "
          f"P95 {np.percentile(sims, 95):.3f}")
    print(f"  真实夏普 {m_str['sharpe']:.3f} → 位于 {pct:.0%} 分位  "
          f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    # ── 对照 3: beta 分解 ──
    print(f"\n=== 对照 3: beta 分解 (vs 等权全市场) ===")
    s, b = res["daily_ret"], ew
    var_b = float(np.var(b, ddof=1))
    beta = float(np.cov(s, b, ddof=1)[0, 1] / var_b) if var_b > 0 else float("nan")
    alpha = float(np.mean(s) - beta * np.mean(b))
    print(f"  beta = {beta:.3f}   alpha = {alpha*TRADING_DAYS:+.2%}/年")
    print(f"  (年化 {m_str['cagr']:+.2%} = {beta:.3f} × 基准年化 + alpha)")

    # ── 逐年 + 剔除最好年 ──
    print(f"\n=== 逐年表现 ===")
    nav_r = res["navs"]
    rr = np.zeros(n)
    rr[1:] = nav_r[1:] / nav_r[:-1] - 1.0
    byy2 = {}
    for y in np.unique(yrs):
        m = yrs == y
        byy2[int(y)] = float(np.prod(1 + rr[m]) - 1)
    for y, v in sorted(byy2.items()):
        print(f"  {y}  {v:+7.2%}")
    chk2 = check_remove_best_year(byy2, label="策略本身")
    print(f"  {format_check(chk2)}")

    out = {
        "config": CFG,
        "benchmarks": {"等权全市场": m_ew, "沪深300买持": m_idx},
        "strategy": {k: v for k, v in m_str.items()},
        "control_等权全市场": {
            "excess_ann": float(ex_ew.mean() * TRADING_DAYS),
            "t": t_stat(ex_ew), "years_positive": f"{pos}/{len(byy)}",
            "remove_best_year": {"通过": chk["通过"], "说明": chk["说明"]},
            "by_year": byy,
        },
        "control_随机选股": {
            "n_trials": args.trials, "random_sharpe_mean": float(sims.mean()),
            "random_sharpe_std": float(sims.std()),
            "random_sharpe_p95": float(np.percentile(sims, 95)),
            "real_sharpe": m_str["sharpe"], "percentile": pct, "pass": pct >= 0.95,
        },
        "beta_decomposition": {"beta": beta, "alpha_annual": alpha * TRADING_DAYS},
        "by_year": byy2,
        "remove_best_year": {"通过": chk2["通过"], "说明": chk2["说明"]},
    }
    (ROOT / "reports/pattern_events/lowvol_vt_control.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/lowvol_vt_control.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

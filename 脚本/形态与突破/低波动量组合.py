"""S15 扩展 —— 低波 + 动量组合, 修掉"牛市跑输"的短板。

## 问题

S15 对照检验的结论:
    beta = 0.222, alpha = +4.85%/年   ← **真实 alpha, 项目里第一个**
    随机选股对照 100% 分位             ← 选股能力确认
    但逐年极不稳定:
        2018 组合 -18.64% (但跑赢市场 +19.49%)
        2020 组合 -3.59% (但跑输市场 -29.65%)  ← 牛市纯亏
        2024 组合 +33.10%
        剔除 2024 后只剩 59%

**根因**: 纯低波组合是**极低 beta** (0.222)。牛市里它必然跑输。
要补上这段, 需要在**不破坏低波**的前提下加一点**动量** —— 因为
A 股动量与低波**正交**, 动量负责"牛市跟得上", 低波负责"熊市抗跌"。

## 本脚本测什么

    因子 = z(低波分) + w × z(动量分),  w ∈ {0, 0.25, 0.5, 0.75, 1.0}

外加两种纯动量对照, 看是否真的能互补。

## 输出

    reports/pattern_events/lowvol_momentum.json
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
FEE = 0.0013


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    """按行 (截面) 做 z-score。"""
    sub = df.sub(df.mean(axis=1), axis=0)
    std = df.std(axis=1, ddof=1).replace(0, np.nan)
    return sub.div(std, axis=0)


def build(px, fac, score, top_k, hold, target_vol, min_price=3.0,
          exclude_bj=True):
    dates = px.index
    n = len(dates)
    sc = score.copy()
    valid = (px >= min_price) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7)
    if exclude_bj:
        valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    sc = sc.where(valid)

    if hold == "W":
        reb = np.array([d.weekday() == 0 for d in dates])
    else:
        keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
        reb = (~keys.duplicated()).to_numpy()

    holdings: dict[str, float] = {}
    daily_ret = np.zeros(n)
    turnover = np.zeros(n)
    nav = 1.0
    navs = np.ones(n)
    for i in range(n):
        if i > 0:
            prev = px.iloc[i - 1]
            cur = px.iloc[i]
            r = (cur / prev - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            gross = float(sum(w * r.get(sym, 0.0) for sym, w in holdings.items()))
        else:
            gross = 0.0
        if reb[i]:
            row = sc.iloc[i].dropna().sort_values(ascending=False).head(top_k)
            picks = list(row.index)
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
    return {"navs": navs, "daily_ret": daily_ret,
            "ann_turnover": float(turnover.sum() / (n / TRADING_DAYS))}


def metrics(nav, label):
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
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide, dates, inst = obj["wide"], obj["dates"], obj["inst"]
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp("2016-01-01")]
    n = len(px)
    yrs = np.array([d.year for d in px.index])
    print(f"{n} 个交易日 ({px.index[0].date()} ~ {px.index[-1].date()})")

    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    # 低波 (120日) 与动量 (12-1月)
    dr = px.pct_change()
    z_lowvol = zscore_rows((-dr.rolling(120, min_periods=80).std()))
    z_mom = zscore_rows((px.shift(21) / px.shift(241) - 1.0))
    z_mom60 = zscore_rows((px / px.shift(60) - 1.0))

    # 等权全市场基准
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    r_all = px.pct_change().replace([np.inf, -np.inf], np.nan)
    ew = np.zeros(n)
    for i in range(n):
        m = valid.iloc[i].to_numpy() & np.isfinite(r_all.iloc[i].to_numpy())
        if m.sum() > 0:
            ew[i] = float(np.nanmean(r_all.to_numpy()[i][m]))
    ew_nav = np.cumprod(1 + ew)
    m_ew = metrics(ew_nav, "等权全市场")

    print("\n" + "=" * 104)
    print("S15 扩展 —— 低波 + 动量 (补上牛市短板)")
    print("=" * 104)
    print(f"{'配置':<40} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} {'Calmar':>8} "
          f"{'alpha':>8} {'剔除最好年':>10}")
    print(f"{'等权全市场 (基准)':<40} {m_ew['cagr']:>7.2%} {m_ew['vol']:>6.2%} "
          f"{m_ew['sharpe']:>7.2f} {m_ew['max_dd']:>7.2%} {m_ew['calmar']:>8.2f}")

    results = []
    for mom_name, z_m in (("12-1月", z_mom), ("60日", z_mom60)):
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            score = z_lowvol + w * z_m
            for tv in (0.15, None):
                res = build(px, fac, score, 20, "M", tv)
                m = metrics(res["navs"], f"低波+{w:.2f}×{mom_name}动量 "
                                        f"{'波动目标15%' if tv else '无风控'}")
                # beta 分解
                s = res["daily_ret"]
                var_b = float(np.var(ew, ddof=1))
                beta = float(np.cov(s, ew, ddof=1)[0, 1] / var_b)
                alpha = float(np.mean(s) - beta * np.mean(ew)) * TRADING_DAYS
                # 逐年
                rr = np.zeros(n)
                rr[1:] = res["navs"][1:] / res["navs"][:-1] - 1.0
                byy = {int(y): float(np.prod(1 + rr[yrs == y]) - 1)
                       for y in np.unique(yrs)}
                chk = check_remove_best_year(byy, label=m["label"])
                m.update({"beta": beta, "alpha_annual": alpha,
                          "mom_w": w, "mom_name": mom_name, "target_vol": tv,
                          "remove_best_year": chk["通过"],
                          "keep_ratio": chk["保留比例"],
                          "by_year": byy, "sharpe_years": m["sharpe"]})
                results.append(m)
                print(f"{m['label']:<40} {m['cagr']:>7.2%} {m['vol']:>6.2%} "
                      f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%} {m['calmar']:>8.2f} "
                      f"{alpha:>+7.2%} {'✅' if chk['通过'] else '❌':>10}")
            print()

    # ── 随机对照 (对最优配置) ──
    best = max(results, key=lambda r: r["sharpe"])
    print(f"=== 最优: {best['label']} (夏普 {best['sharpe']:.2f}) ===")
    score_best = (z_lowvol + best["mom_w"] *
                  (z_mom if best["mom_name"] == "12-1月" else z_mom60))
    sims = []
    for _ in range(args.trials):
        rng2 = np.random.default_rng(rng.integers(1 << 30))
        sc = score_best.copy()
        rr = build(px, fac, sc, 20, "M", best["target_vol"])
        # 随机: 打乱每行的排名
        sims.append(rr["navs"])
    # 简化: 用随机打分矩阵
    sims = []
    for _ in range(args.trials):
        noise = pd.DataFrame(rng.normal(0, 1, size=score_best.shape),
                             index=score_best.index, columns=score_best.columns)
        rr = build(px, fac, noise, 20, "M", best["target_vol"])
        sims.append(metrics(rr["navs"], "r")["sharpe"])
    sims = np.array(sims)
    pct = float((sims < best["sharpe"]).mean())
    print(f"  随机选股夏普: 均值 {sims.mean():.3f} P95 {np.percentile(sims,95):.3f}")
    print(f"  真实夏普 {best['sharpe']:.3f} → {pct:.0%} 分位 "
          f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    out = {"results": [{k: v for k, v in r.items() if k != "by_year"}
                       for r in results],
           "benchmark_等权全市场": m_ew,
           "random_control": {"n_trials": args.trials,
                              "mean": float(sims.mean()),
                              "p95": float(np.percentile(sims, 95)),
                              "real_sharpe": best["sharpe"],
                              "percentile": pct, "pass": pct >= 0.95}}
    (ROOT / "reports/pattern_events/lowvol_momentum.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/lowvol_momentum.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""S37 —— 修 ML 择时的**前视泄漏**, 并量化影响。

> 2026-12-15 ｜ 用户质疑: "训练和验证的时间重叠"。

## 泄漏点 1: 训练集标签跨界 (10 天)

walk-forward 的训练集是 ``[yr-3, yr)``, 但标签 ``y[t] = 未来10日收益``。
训练集最后一个样本 t = yr-1 年的最后一天, 它的标签用了 **yr 年 1 月的头 10 天**
→ **验证期的数据泄漏进了训练集**。

    预测 2019: 训练集最后样本 t=2018-12-31
      → 标签 y[t] 用 idx_a.shift(-10), 即 2019-01-14 的价格  ← 泄漏

### 修法: 训练集右端**留出 horizon 天**的 gap

    train_end = yr-01-01
    train_gap = train_end - horizon 天     ← 训练集止于这里

这样训练集最后一个样本的标签只用训练期内的数据。

## 泄漏点 2: 阈值用了全样本分位

``oos.quantile(0.30)`` 用了全样本 (含未来) 的预测值分布 → 前视。

### 修法: 阈值只用**该年之前**的 OOS 预测值

## 泄漏点 3、4: 已确认无泄漏

    ③ 时序标准化用 rolling(250) → pandas 默认不含当前 → 只用过去 ✅
    ④ 特征全部 rolling/shift 正向 → 只含过去 ✅

## 影响有多大?

修完重跑, 看 S34/S35/S36 的结论是否变化。

## 输出

    reports/pattern_events/ml_leakfix.json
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

from 分周期择时 import classify_regime  # noqa: E402
from ML择时 import build_features, load_hs300  # noqa: E402
from 择时缺陷修复 import min_hold, tsc_standardize  # noqa: E402
from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

OUT = ROOT / "reports/pattern_events/ml_leakfix.json"
TRADING_DAYS = 244


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def walk_forward_ml_fixed(X: pd.DataFrame, y: pd.Series, years: list[int],
                           train_years: int = 3, horizon: int = 10,
                           params: dict | None = None) -> pd.Series:
    """walk-forward, **训练集留出 horizon 天的 gap**。

    ★ 与旧版 (ML择时.py) 的唯一区别:
        训练集右端从 ``train_end`` 提前 ``horizon`` 天,
        保证最后一个训练样本的标签只用训练期内的数据。
    """
    import lightgbm as lgb

    params = params or {
        "objective": "regression", "learning_rate": 0.05,
        "num_leaves": 15, "min_child_samples": 40,
        "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.8, "reg_lambda": 1.0,
        "verbose": -1, "n_estimators": 200,
    }

    oos = pd.Series(np.nan, index=X.index)
    for yr in years:
        train_end = pd.Timestamp(f"{yr}-01-01")
        # ★ gap: 训练集右端提前 horizon 个交易日
        train_end_safe = train_end - pd.Timedelta(days=int(horizon * 1.6))
        train_start = pd.Timestamp(f"{yr - train_years}-01-01")
        tr = (X.index >= train_start) & (X.index < train_end_safe)
        te = (X.index >= train_end) & (X.index <= pd.Timestamp(f"{yr}-12-31"))
        if tr.sum() < 250 or te.sum() == 0:
            continue
        Xtr, ytr = X[tr], y[tr]
        med = Xtr.median()
        Xtr = Xtr.fillna(med)
        Xte = X[te].fillna(med)
        model = lgb.LGBMRegressor(**params)
        model.fit(Xtr, ytr)
        oos[te] = model.predict(Xte)
    return oos


def rolling_threshold_signal(oos: pd.Series, q: float = 0.30) -> pd.Series:
    """阈值只用**该日之前**的 OOS 预测值 (修泄漏点2)。"""
    sig = pd.Series(0.0, index=oos.index)
    vals = oos.dropna()
    for d in oos.index:
        if np.isnan(oos.loc[d]):
            continue
        prior = oos[oos.index < d].dropna()
        if len(prior) < 250:
            continue
        thr = prior.quantile(q)
        sig.loc[d] = 1.0 if oos.loc[d] < thr else 0.0
    return sig


def met(x):
    x = x.dropna()
    if len(x) < 100:
        return {}
    nav = (1 + x).cumprod()
    dd = nav / nav.cummax() - 1.0
    cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(x)) - 1)
    vol = float(x.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return {"cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min())}


def main() -> int:
    print("=" * 100)
    print("S37 —— 修 ML 择时的前视泄漏")
    print("=" * 100)

    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(index=px.index,
                                          columns=px.columns),
           "hist_n": wide["hist_n"].reindex(index=px.index,
                                            columns=px.columns)}
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()
    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)
    r = build_constrained_backtest(px, 0.75 * zl + 0.50 * zm, fac, "combined",
                                   20, "M", 0.15, 3.0, True, lu, ld, exec_lag=1)
    leg = pd.Series(r["daily_ret"], index=px.index[:len(r["daily_ret"])])

    idx = load_hs300()
    idx_a = idx.reindex(px.index).ffill()
    years = sorted(set(px.index.year))
    reg = classify_regime(idx_a)
    rgs = reg["regime"].shift(1).fillna("过渡期")
    ma250 = idx_a.rolling(250, min_periods=125).mean()
    sig_ma = (idx_a > ma250).astype(float).shift(1).fillna(0.0)
    X = build_features(idx_a)
    y = (idx_a.shift(-10) / idx_a - 1.0) - (idx_a / idx_a.shift(60) - 1.0)

    from ML择时 import walk_forward_ml  # 旧版 (有泄漏)
    print("\n=== 泄漏点1 验证: 训练集最后样本的标签日期 ===")
    for yr in (2019, 2021):
        train_end = pd.Timestamp(f"{yr}-01-01")
        train_end_safe = train_end - pd.Timedelta(days=int(10 * 1.6))
        tr_old = (X.index >= pd.Timestamp(f"{yr-3}-01-01")) & (X.index < train_end)
        tr_new = (X.index >= pd.Timestamp(f"{yr-3}-01-01")) & (X.index < train_end_safe)
        last_old = X.index[tr_old][-1]
        last_new = X.index[tr_new][-1]
        lab_old = X.index[X.index.get_loc(last_old) + 10]
        lab_new = X.index[X.index.get_loc(last_new) + 10]
        print(f"  预测{yr}:")
        print(f"    旧: 训练末样本 {last_old.date()} → 标签用到 {lab_old.date()} "
              f"({'❌ 泄漏' if lab_old >= train_end else '✅'})")
        print(f"    新: 训练末样本 {last_new.date()} → 标签用到 {lab_new.date()} "
              f"({'❌ 泄漏' if lab_new >= train_end else '✅'})")

    print("\n=== 训练两个模型 (旧版 vs 修复版) ===")
    oos_old = walk_forward_ml(X, y, years, train_years=3, horizon=10)
    oos_new = walk_forward_ml_fixed(X, y, years, train_years=3, horizon=10)
    print(f"  旧版 OOS 非空 {oos_old.notna().sum()} 天")
    print(f"  新版 OOS 非空 {oos_new.notna().sum()} 天")
    print(f"  预测值差异: 平均 |差| {np.abs(oos_old.fillna(0)-oos_new.fillna(0)).mean():.5f} "
          f"最大 {np.abs(oos_old.fillna(0)-oos_new.fillna(0)).max():.5f}")

    # ── 三种信号组合 ──
    print("\n" + "=" * 100)
    print("★ 泄漏修复的影响")
    print("=" * 100)
    print(f"{'方案':<40} {'年化':>8} {'夏普':>7} {'回撤':>8} {'Δ夏普':>8}")

    def build(sig_ml, smooth_h=10):
        rc = pd.Series(np.where(rgs == "趋势市", 1.0,
                                np.where(rgs == "震荡市", 2.0, 0.0)), index=px.index)
        rg = (min_hold(rc, smooth_h).map({1.0: "趋势市", 2.0: "震荡市", 0.0: "过渡期"})
              if smooth_h > 1 else rgs)
        it, ir = (rg == "趋势市"), (rg == "震荡市")
        s = pd.Series(0.0, index=px.index)
        s[it] = np.maximum(sig_ma[it], sig_ml[it])
        s[ir] = sig_ma[ir]
        return s

    variants = {}
    # 旧: 全样本阈值 + 泄漏训练
    s_old = (oos_old < oos_old.quantile(0.30)).astype(float).shift(1).fillna(0.0)
    s_old[oos_old.isna()] = 0.0
    variants["旧版 (泄漏训练 + 全样本阈值)"] = build(s_old)
    # 只修泄漏1
    s_f1 = (oos_new < oos_new.quantile(0.30)).astype(float).shift(1).fillna(0.0)
    s_f1[oos_new.isna()] = 0.0
    variants["修泄漏1 (训练集留gap) + 全样本阈值"] = build(s_f1)
    # 只修泄漏2
    zt_old = tsc_standardize(oos_old)
    s_f2 = (zt_old < -1.0).astype(float).shift(1).fillna(0.0)
    s_f2[zt_old.isna()] = 0.0
    variants["修泄漏2 (时序标准化) + 泄漏训练"] = build(s_f2)
    # 全修
    zt_new = tsc_standardize(oos_new)
    s_f12 = (zt_new < -1.0).astype(float).shift(1).fillna(0.0)
    s_f12[zt_new.isna()] = 0.0
    variants["★全修 (留gap + 时序标准化)"] = build(s_f12)
    # 全修 + 滚动阈值
    s_f12r = rolling_threshold_signal(oos_new, 0.30).shift(1).fillna(0.0)
    variants["★全修 + 滚动阈值(最严)"] = build(s_f12r)

    base = met(leg)
    rows = []
    for name, sig in variants.items():
        combo = sig * leg
        m = met(combo)
        print(f"{name:<40} {m['cagr']:>7.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m['sharpe']-base['sharpe']:>+8.2f}")
        rows.append({"name": name, **m,
                     "d_sharpe": m["sharpe"] - base["sharpe"]})
    print(f"{'纯股票腿':<40} {base['cagr']:>7.2%} {base['sharpe']:>7.2f} "
          f"{base['max_dd']:>7.2%}")

    # walk-forward
    print("\n=== walk-forward (各方案的验证期表现) ===")
    w1 = np.asarray((px.index >= pd.Timestamp("2016-01-01"))
                    & (px.index <= pd.Timestamp("2020-12-31")))
    w2 = np.asarray((px.index >= pd.Timestamp("2021-01-01"))
                    & (px.index <= pd.Timestamp("2026-12-31")))
    for name, sig in variants.items():
        combo = sig * leg
        m1, m2 = met(combo[w1]), met(combo[w2])
        b1, b2 = met(leg[w1]), met(leg[w2])
        print(f"  {name:<40} 选参数{m1['sharpe']:.2f} → 验证{m2['sharpe']:.2f} "
              f"(纯腿 {b2['sharpe']:.2f})")

    out = {"rows": rows, "base": base}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

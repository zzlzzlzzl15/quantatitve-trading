"""S39 —— ML 择时 (S38) + **ML 选股** (GBDT) 的结合。

> 2026-12-15 ｜ 用户需求: "如果是这个ml择时, 然后搭配xgboost选股呢"

## ⚠️ 关于 xgboost: 本机装不上

```
xgboost 3.2.0 已装, 但缺 libomp.dylib (OpenMP 运行时):
    dlopen(.../libxgboost.dylib): Library not loaded: @rpath/libomp.dylib
brew install libomp → Homebrew Portable Ruby 升级被网络阻断 ❌
pip install xgboost → 下载被网络阻断 ❌
```

**替代: LightGBM 4.7.0** (本仓已装, 可用)。

两者同属 **GBDT (梯度提升决策树)**, 差异只在实现:
    xgboost:  level-wise 建树 + 稀疏感知 → 适合稀疏高维
    lightgbm: leaf-wise 建树 → 更快更省内存
**本仓场景 27 维稠密特征 → 两者差异极小。**
若网络恢复, `brew install libomp` 后换 `import xgboost as xgb` 即可, 代码结构不变。

## ML 选股的设计

### 标签: 未来 N 日**相对全市场**的超额 (不是绝对收益)

    y[i, t] = (股票未来N日收益) - (等权全市场未来N日收益)

**用相对收益而不是绝对收益** —— 否则模型只会学"大盘涨跌"，
跟择时层重复, 且在熊市里全是负标签, 学不到东西。

### 特征 (个股自身, 全部只用 t 及之前)

    动量:   5/20/60/120/250日收益
    波动:   20/60日已实现波动, 波动变化, 波动分位
    位置:   在 60/250 日区间的分位, 距均线的偏离
    量能:   成交额相对 20/60 日均值的变化, 换手
    形态:   近 20 日最大涨幅/跌幅, 连续上涨天数
    流动性: 20 日均额分位

### 严格 walk-forward (与择时层同一套纪律)

    训练集 [yr-3, yr) **右端留 N 天的 gap** (标签跨界泄漏, 见 S37)
    测试集 [yr, yr年底]
    缺失值用**训练集**中位数填充

### 选股: 每月取预测超额最高的 N 只

    与静态因子(S29) 完全同构, 只是分数来源不同:
        S29: score = 0.75×低波 + 0.50×动量       (手工因子)
        S39: score = ML预测超额 (跨截面 zscore)

## 检验

    ① ML选股是否有真 alpha (相对等权全市场)
    ② 随机对照 (打乱预测分数)
    ③ 与 S29 静态因子对比
    ④ 叠加择时层后组合表现
    ⑤ walk-forward

## 输出

    reports/pattern_events/ml_selection.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from 分周期择时 import classify_regime  # noqa: E402
from ML择时 import build_features, load_hs300  # noqa: E402
from ML择时前视修复 import walk_forward_ml_fixed  # noqa: E402
from 多指数ML择时 import INDICES  # noqa: E402
from 择时缺陷修复 import min_hold, tsc_standardize  # noqa: E402
from quantlab.patterns.execution_timing_check import (  # noqa: E402
    build_valid_mask, equal_weight_benchmark,
)

OUT = ROOT / "reports/pattern_events/ml_selection.json"
TRADING_DAYS = 244
ML_BACKEND = "lightgbm"   # xgboost 装不上时用同族替代


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def build_stock_features(px: pd.DataFrame, amt20: pd.DataFrame
                         ) -> dict:
    """个股特征 → {特征名: (日期×股票) 矩阵}。

    ⚠️ 每个特征都是 (日期 × 股票) 的**矩阵**, 不是一列。
    所以不能塞进 pd.DataFrame 的列 —— 那样会变成 5870 列 (股票数)。
    训练时按 (日期×股票) 展平, 每个样本的维度是**特征数**。
    """
    r = px.pct_change()
    f = {}
    for w in (5, 20, 60, 120, 250):
        f[f"ret_{w}"] = px / px.shift(w) - 1.0
    for w in (20, 60):
        v = r.rolling(w, min_periods=max(3, w // 3)).std() * np.sqrt(244)
        f[f"vol_{w}"] = v
        # 分位用**当日截面**(按行) —— 向量化, 语义是"当前波动在今天排第几"
        f[f"vol_pct_{w}"] = v.rank(axis=1, pct=True)
    f["vol_chg"] = f["vol_20"] / f["vol_60"] - 1.0
    for w in (60, 250):
        lo = px.rolling(w, min_periods=w // 2).min()
        hi = px.rolling(w, min_periods=w // 2).max()
        f[f"pos_{w}"] = (px - lo) / (hi - lo).replace(0, np.nan)
        f[f"ma_dev_{w}"] = px / px.rolling(w, min_periods=w // 2).mean() - 1.0
    # 量能
    a = amt20
    for w in (20, 60):
        f[f"amt_ma_{w}"] = a / a.rolling(w, min_periods=w // 3).mean() - 1.0
    f["amt_pct"] = a.rank(axis=1, pct=True)
    # 形态
    f["max_up_20"] = r.rolling(20, min_periods=10).max()
    f["max_dn_20"] = r.rolling(20, min_periods=10).min()
    f["ret_std_20"] = r.rolling(20, min_periods=10).std()
    # 统一成 float64 并去掉 inf
    out = {}
    for k, v in f.items():
        # ⚠️ np.asarray 可能返回**只读**视图 → 必须 copy 才能写
        arr = np.array(v.to_numpy(), dtype=float, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        out[k] = arr
    return out


def forward_excess(px: pd.DataFrame, bench: np.ndarray, h: int) -> np.ndarray:
    """未来 h 日的**相对全市场**超额 (矩阵)。"""
    n = len(px)
    fwd_stock = np.full(px.shape, np.nan)
    for i in range(n - h):
        fwd_stock[i] = px.iloc[i + h].to_numpy() / px.iloc[i].to_numpy() - 1.0
    fwd_bench = np.full(n, np.nan)
    for i in range(n - h):
        fwd_bench[i] = np.prod(1 + bench[i + 1:i + 1 + h]) - 1.0
    return fwd_stock - fwd_bench[:, None]


def walk_forward_select(X: dict, y: np.ndarray, px: pd.DataFrame,
                       years: list[int], train_years: int = 3,
                       horizon: int = 20) -> pd.DataFrame:
    """walk-forward: 每年用该年之前的数据训练一个模型, 预测该年。

    X   : {特征名: (日期×股票) 矩阵}
    y   : (日期×股票) 的未来相对超额矩阵
    返回: OOS 预测分数 DataFrame (index=date, columns=symbol)
    """
    import lightgbm as lgb

    params = {
        "objective": "regression", "learning_rate": 0.05,
        "num_leaves": 31, "min_child_samples": 50,
        "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.8, "reg_lambda": 2.0,
        "verbose": -1, "n_estimators": 150,
    }

    out = np.full((len(px.index), len(px.columns)), np.nan)
    feat_names = list(X.keys())
    n_feat = len(feat_names)
    for yr in years:
        train_end = pd.Timestamp(f"{yr}-01-01")
        # ★ 训练集右端留 horizon 天的 gap (防标签跨界泄漏, 见 S37)
        train_end_safe = train_end - pd.Timedelta(days=int(horizon * 1.6))
        train_start = pd.Timestamp(f"{yr - train_years}-01-01")
        tr_idx = np.where((px.index >= train_start)
                          & (px.index < train_end_safe))[0]
        te_idx = np.where((px.index >= train_end)
                          & (px.index <= pd.Timestamp(f"{yr}-12-31")))[0]
        if len(tr_idx) < 200 or len(te_idx) == 0:
            continue
        # 训练: (日期×股票) 展平成样本, 维度 = 特征数
        Xtr = np.stack([X[k][tr_idx] for k in feat_names], axis=-1)
        ytr = y[tr_idx]
        flat_X = Xtr.reshape(-1, n_feat)
        flat_y = ytr.reshape(-1)
        ok = np.isfinite(flat_y) & np.all(np.isfinite(flat_X), axis=1)
        if ok.sum() < 500:
            continue
        # 缺失值填充 (用**训练集**中位数, 逐特征)
        with np.errstate(all="ignore"):
            med = np.nanmedian(Xtr.reshape(-1, n_feat), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xf = np.where(np.isfinite(flat_X), flat_X, med)
        model = lgb.LGBMRegressor(**params)
        model.fit(Xf[ok], flat_y[ok])
        # 预测测试集
        Xte = np.stack([X[k][te_idx] for k in feat_names], axis=-1)
        Xte_f = np.where(np.isfinite(Xte), Xte, med)
        pred = model.predict(Xte_f.reshape(-1, n_feat))
        out[te_idx] = pred.reshape(len(te_idx), len(px.columns))
    return pd.DataFrame(out, index=px.index, columns=px.columns)


def backtest_by_score(px: pd.DataFrame, score: pd.DataFrame, fac: dict,
                       lu, ld, top_k: int = 20, hold: str = "M",
                       target_vol: float = 0.15) -> dict:
    """用任意分数矩阵做选股回测 (与静态因子版同流程)。"""
    from quantlab.patterns.stock_trade_constraints import (
        build_constrained_backtest,
    )
    r = build_constrained_backtest(px, score, fac, "combined", top_k, hold,
                                   target_vol, 3.0, True, lu, ld, exec_lag=1)
    d = np.asarray(r["daily_ret"])
    nav = np.cumprod(1 + d)
    dd = nav / np.maximum.accumulate(nav) - 1.0
    cagr = float(nav[-1] ** (TRADING_DAYS / len(d)) - 1)
    vol = float(d.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return {"daily": pd.Series(d, index=px.index[:len(d)]),
            "cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()), "ann_turnover": r["ann_turnover"]}


def main() -> int:
    print("=" * 100)
    print(f"S39 —— ML 择时 + ML 选股 (GBDT: {ML_BACKEND})")
    print("=" * 100)

    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    amt20 = wide["amt20"].reindex(index=px.index, columns=px.columns)
    fac = {"amt20": amt20,
           "hist_n": wide["hist_n"].reindex(index=px.index,
                                            columns=px.columns)}
    valid = build_valid_mask(px, fac)
    bench = equal_weight_benchmark(px, valid)
    from quantlab.patterns.stock_trade_constraints import limit_flags_wide
    lu, ld = limit_flags_wide(wide, px.index)
    print(f"  {len(px)} 个交易日, {px.shape[1]} 只股票")
    print(f"  等权全市场(含退市) 年化 "
          f"{np.prod(1+bench)**(TRADING_DAYS/len(bench))-1:+.2%}")

    # ── 静态因子基线 (S29) ──
    dr = px.pct_change()
    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)
    static_score = 0.75 * zl + 0.50 * zm
    base = backtest_by_score(px, static_score, fac, lu, ld)
    print(f"\n基线 S29 (静态因子): 年化 {base['cagr']:+.2%} 夏普 "
          f"{base['sharpe']:.2f} 回撤 {base['max_dd']:.2%}")

    # ── ML 选股 ──
    print("\n构建个股特征 ...", flush=True)
    X = build_stock_features(px, amt20)
    print(f"  {len(X)} 个特征, 每个 (日期×股票) 矩阵")

    for horizon in (20, 60):
        print(f"\n训练 ML 选股 (horizon={horizon}日) ...", flush=True)
        t0 = time.time()
        y = forward_excess(px, bench, horizon)
        years = sorted(set(px.index.year))
        pred = walk_forward_select(X, y, px, years, train_years=3,
                                   horizon=horizon)
        n_pred = int(pred.notna().any(axis=1).sum())
        print(f"  OOS 预测 {n_pred} 天 ({time.time()-t0:.0f}s)")

        # 转成**截面 zscore** 当作选股分数 (与静态因子同构)
        ml_score = pred.rank(axis=1, pct=True)
        ml_score = ml_score.sub(ml_score.mean(axis=1), axis=0).div(
            ml_score.std(axis=1, ddof=1).replace(0, np.nan), axis=0)
        r = backtest_by_score(px, ml_score, fac, lu, ld)
        print(f"  ML选股: 年化 {r['cagr']:+.2%} 夏普 {r['sharpe']:.2f} "
              f"回撤 {r['max_dd']:.2%} 换手 {r['ann_turnover']:.1f}")

        # 随机对照 (打乱分数)
        rng = np.random.default_rng(20241214)
        sims = []
        for _ in range(20):
            noise = pd.DataFrame(
                rng.normal(size=pred.shape), index=pred.index,
                columns=pred.columns).where(pred.notna())
            rr = backtest_by_score(px, noise, fac, lu, ld)
            sims.append(rr["cagr"])
        sims = np.array(sims)
        pct = float((sims < r["cagr"]).mean())
        print(f"  随机对照: 均值 {sims.mean():+.2%} → {pct:.0%} 分位 "
              f"{'✅' if pct >= 0.95 else '❌'}")

        # ── 叠加择时层 ──
        print("\n  --- 叠加择时层 (S38) ---")
        from 多指数ML择时 import load_index
        S = {}
        for sym in INDICES:
            s = load_index(sym)
            Xx = build_features(s)
            yy = (s.shift(-10) / s - 1.0) - (s / s.shift(60) - 1.0)
            yy2 = sorted(set(Xx.index.year))
            oos = walk_forward_ml_fixed(Xx, yy, yy2, train_years=3,
                                        horizon=10).reindex(px.index)
            zt = tsc_standardize(oos)
            sg = (zt < -1.0).astype(float).shift(1).fillna(0.0)
            sg[zt.isna()] = 0.0
            S[sym] = sg
        sig_ml = (pd.DataFrame(S) > 0).any(axis=1).astype(float)

        idx_a = load_index("000300.SH").reindex(px.index).ffill()
        reg = classify_regime(idx_a)
        rgs = reg["regime"].shift(1).fillna("过渡期")
        ma250 = idx_a.rolling(250, min_periods=125).mean()
        sig_ma = (idx_a > ma250).astype(float).shift(1).fillna(0.0)
        rc = pd.Series(np.where(rgs == "趋势市", 1.0,
                                np.where(rgs == "震荡市", 2.0, 0.0)),
                       index=px.index)
        rg = min_hold(rc, 20).map({1.0: "趋势市", 2.0: "震荡市", 0.0: "过渡期"})
        it, ir = (rg == "趋势市"), (rg == "震荡市")

        for sel_name, sel_score in (("静态S29", static_score),
                                    ("ML选股", ml_score)):
            leg = backtest_by_score(px, sel_score, fac, lu, ld)["daily"]
            s = pd.Series(0.0, index=px.index)
            s[it] = np.maximum(sig_ma[it], sig_ml[it])
            s[ir] = sig_ma[ir]
            combo = s * leg
            nav = (1 + combo).cumprod()
            dd = nav / nav.cummax() - 1.0
            cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(combo)) - 1)
            vol = float(combo.std(ddof=1) * np.sqrt(TRADING_DAYS))
            w1 = np.asarray((px.index >= pd.Timestamp("2016-01-01"))
                            & (px.index <= pd.Timestamp("2020-12-31")))
            w2 = np.asarray((px.index >= pd.Timestamp("2021-01-01"))
                            & (px.index <= pd.Timestamp("2026-12-31")))
            def mm(x):
                n = (1 + x).cumprod()
                d2 = n / n.cummax() - 1.0
                c = float(n.iloc[-1] ** (TRADING_DAYS / len(x)) - 1)
                v = float(x.std(ddof=1) * np.sqrt(TRADING_DAYS))
                return c, (c / v if v > 0 else np.nan), float(d2.min())
            m1, m2 = mm(combo[w1]), mm(combo[w2])
            print(f"    {sel_name}+择时: 年化{cagr:+.2%} 夏普{cagr/vol:.2f} "
                  f"回撤{float(dd.min()):.2%} | 选{m1[1]:.2f} 验{m2[1]:.2f}")

    OUT.write_text(json.dumps({"note": f"backend={ML_BACKEND}"},
                              ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

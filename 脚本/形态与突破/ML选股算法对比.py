"""4 种算法家族跑同一任务 —— 判断 ML 选股失败是算法问题还是结构问题。"""
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
sys.path.insert(0, "脚本/形态与突破")

import pickle

from ML择时加ML选股 import (build_stock_features, forward_excess,
                             backtest_by_score)
from quantlab.patterns.execution_timing_check import (build_valid_mask,
                                                      equal_weight_benchmark)
from quantlab.patterns.stock_trade_constraints import limit_flags_wide

with open("reports/stock_rotation/prepare_cache.pkl", "rb") as f:
    obj = pickle.load(f)
wide = obj["wide"]
px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
amt20 = wide["amt20"].reindex(index=px.index, columns=px.columns)
fac = {"amt20": amt20,
       "hist_n": wide["hist_n"].reindex(index=px.index, columns=px.columns)}
valid = build_valid_mask(px, fac)
bench = equal_weight_benchmark(px, valid)
lu, ld = limit_flags_wide(wide, px.index)
X = build_stock_features(px, amt20)
years = sorted(set(px.index.year))
y = forward_excess(px, bench, 20)
fnames = list(X.keys())
nf = len(fnames)


def wf(model_fn, horizon=20):
    out = np.full((len(px.index), len(px.columns)), np.nan)
    for yr in years:
        te = pd.Timestamp(f"{yr}-01-01")
        tes = te - pd.Timedelta(days=int(horizon * 1.6))
        ts = pd.Timestamp(f"{yr - 3}-01-01")
        tr = np.where((px.index >= ts) & (px.index < tes))[0]
        ti = np.where((px.index >= te)
                      & (px.index <= pd.Timestamp(f"{yr}-12-31")))[0]
        if len(tr) < 200 or len(ti) == 0:
            continue
        Xtr = np.stack([X[k][tr] for k in fnames], axis=-1)
        ytr = y[tr]
        fX = Xtr.reshape(-1, nf)
        fy = ytr.reshape(-1)
        ok = np.isfinite(fy) & np.all(np.isfinite(fX), axis=1)
        if ok.sum() < 500:
            continue
        with np.errstate(all="ignore"):
            med = np.nanmedian(Xtr.reshape(-1, nf), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        fX = np.where(np.isfinite(fX), fX, med)
        m = model_fn()
        m.fit(fX[ok], fy[ok])
        Xte = np.stack([X[k][ti] for k in fnames], axis=-1)
        Xte = np.where(np.isfinite(Xte), Xte, med)
        out[ti] = m.predict(Xte.reshape(-1, nf)).reshape(len(ti),
                                                      len(px.columns))
    return pd.DataFrame(out, index=px.index, columns=px.columns)


w = pd.Series(bench, index=px.index)


def beta_of(score):
    bs = []
    for d in px.index[::40]:
        i = px.index.get_loc(d)
        s = score.iloc[i].dropna().sort_values(ascending=False).head(20)
        if len(s) < 20:
            continue
        sub = px[s.index].pct_change().mean(axis=1)
        m = (sub.index >= px.index[max(0, i - 120)]) & (sub.index <= px.index[i])
        if m.sum() > 60 and w[m].var() > 0:
            bs.append(sub[m].cov(w[m]) / w[m].var())
    return np.nanmean(bs) if bs else np.nan


from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

print("=== 同一任务 (ML选股, 未来20日相对超额), 不同算法家族 ===")
print(f"{'算法':<28} {'年化':>9} {'夏普':>7} {'回撤':>9} {'选中股beta':>11}")
algos = [
    ("HistGB (sklearn GBDT)",
     lambda: HistGradientBoostingRegressor(
         max_iter=120, learning_rate=0.06, max_leaf_nodes=31,
         min_samples_leaf=50, l2_regularization=2.0)),
    ("Ridge (线性模型)", lambda: Ridge(alpha=10.0)),
]
for nm, fn in algos:
    pred = wf(fn)
    sc = pred.rank(axis=1, pct=True)
    r = backtest_by_score(px, sc, fac, lu, ld)
    print(f"{nm:<28} {r['cagr']:>+8.2%} {r['sharpe']:>7.2f} "
          f"{r['max_dd']:>8.2%} {beta_of(sc):>11.3f}")

print()
print("已知结果 (上一轮跑的):")
known = [
    ("LightGBM (leaf-wise GBDT)", -2.00, -0.13, -55.09, 0.993),
    ("RandomForest (bagging)", -0.44, -0.03, -51.65, 1.019),
    ("Ridge (线性, 上一轮)", 0.43, 0.03, -48.92, 0.714),
]
for nm, c, s, d, b in known:
    print(f"{nm:<28} {c:>+8.2f}% {s:>7.2f} {d:>8.2f}% {b:>11.3f}")
print(f"{'静态因子 S29 (对照)':<28} {'+6.56':>8}% {'0.44':>7} "
      f"{'-37.86':>8}% {'0.721':>11}")

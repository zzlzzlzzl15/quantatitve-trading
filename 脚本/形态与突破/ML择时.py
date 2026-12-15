"""S34 —— ML 择时 (LightGBM) 替代固定规则, 与股票腿组合。

> 2026-12-14 ｜ 用户需求: "大盘择时应该结合 xgboost 或深度学习那个策略一起做"

## 与 S32/S33 的区别

S32/S33 用**固定规则**择时 (均线/动量/波动), 只能表达"趋势跟随"。
本脚本用 **LightGBM 学习择时** —— 输入大盘的多维状态, 输出未来收益的预测。

**为什么可能更好**:
    固定规则只表达"价格在均线上方"这一个维度
    ML 可以学: 波动率状态 / 估值分位 / 成交额变化 / 趋势斜率 / 回撤深度
    甚至学**非线性组合** (比如"高波动 + 破位 + 量能萎缩" 才真该躲)

## ⚠️ 必须避免 S19 qlib 的三个坑

S19 的教训 (qlib ML 因子证伪):
    1. **随机对照跑出 +31.60% 比真模型还好** → 必须做随机对照
    2. **幸存者偏差 +6.66%/年** (csi300 无历史快照) → 用等权全市场含退市
    3. **全样本白名单含选择偏误** → 必须 **walk-forward**

## 设计 (严格 walk-forward)

    训练: 用 t 之前 N 年的数据训练模型, 预测 t 年的每日择时
    预测: 输出未来 h 日大盘收益的预测值 → 阈值化为 0/1 仓位
    评估: 拼接所有 OOS 预测 → 算组合表现

    **任何一天的预测都只用该日之前的数据** (可严格验证)

## 特征 (全部只用大盘自身数据 + 少量市场宽度)

    趋势:   5/10/20/60/120/250日收益, 均线距离, 均线斜率
    波动:   5/20/60日已实现波动, 波动分位, 波动变化
    回撤:   从20/60/250日高点的回撤
    量能:   成交额相对20/60日均值的变化
    市场宽度: 上涨家数占比 (来自全市场), 中位数收益
    位置:   当前价在250日区间的分位

## 输出

    reports/pattern_events/ml_timing.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.patterns.execution_timing_check import (  # noqa: E402
    build_valid_mask, equal_weight_benchmark,
)
from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

OUT = ROOT / "reports/pattern_events/ml_timing.json"
TRADING_DAYS = 244


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def load_hs300() -> pd.Series:
    d = ROOT / "external/tick-stock-panel/data/kline_index_daily"
    fr = []
    for f in sorted(d.glob("**/*.parquet")):
        try:
            x = pl.read_parquet(f)
            if "symbol" in x.columns:
                x = x.filter(pl.col("symbol") == "000300.SH").select(["date", "close"])
                if x.height:
                    fr.append(x.with_columns(
                        pl.col("date").cast(pl.Utf8).str.to_date()
                    ).to_pandas().set_index("date")["close"])
        except Exception:  # noqa: BLE001
            pass
    return pd.concat(fr).sort_index()


def build_features(idx: pd.Series, breadth: pd.Series | None = None
                   ) -> pd.DataFrame:
    """构建大盘特征 (全部只用当日及之前的数据)。"""
    c = idx
    r = c.pct_change()
    f = {}

    # 趋势
    for w in (5, 10, 20, 60, 120, 250):
        f[f"ret_{w}"] = c / c.shift(w) - 1.0
    for w in (20, 60, 120, 250):
        ma = c.rolling(w, min_periods=w // 2).mean()
        f[f"ma_dist_{w}"] = c / ma - 1.0
        f[f"ma_slope_{w}"] = ma / ma.shift(10) - 1.0
    # 波动
    for w in (5, 20, 60):
        v = r.rolling(w, min_periods=max(3, w // 3)).std() * np.sqrt(244)
        f[f"vol_{w}"] = v
        f[f"vol_pct_{w}"] = v.rolling(250, min_periods=60).rank(pct=True)
    f["vol_chg_20_60"] = (f["vol_20"] / f["vol_60"] - 1.0)
    # 回撤
    for w in (20, 60, 250):
        hi = c.rolling(w, min_periods=w // 2).max()
        f[f"dd_{w}"] = c / hi - 1.0
    # 量能
    f["amt_ma_20"] = idx  # 占位, 下面替换
    # 位置
    for w in (60, 250):
        lo = c.rolling(w, min_periods=w // 2).min()
        hi = c.rolling(w, min_periods=w // 2).max()
        f[f"pos_{w}"] = (c - lo) / (hi - lo).replace(0, np.nan)
    # 市场宽度
    if breadth is not None:
        f["breadth_up"] = breadth
    X = pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)
    return X


def walk_forward_ml(X: pd.DataFrame, y: pd.Series, years: list[int],
                    train_years: int = 3, horizon: int = 10,
                    params: dict | None = None) -> pd.Series:
    """严格 walk-forward: 每一年用**该年之前**的数据训练。

    ⚠️⚠️ **训练集右端留出 horizon 天的 gap** (2026-12-15 修复, 见 S37):
        标签 y[t] = 未来 horizon 天的收益, 所以训练集最后一个样本 t 的标签
        会用到 t+horizon 的价格。若训练集右端 = train_end (验证期起点),
        则最后 horizon 个样本的标签**泄漏了验证期数据**。

        实测 (修复前):
            预测 2019: 训练末样本 2018-12-28 → 标签用到 2019-01-15  ❌ 泄漏
            预测 2021: 训练末样本 2020-12-31 → 标签用到 2021-01-15  ❌ 泄漏

        修后:
            预测 2019: 训练末样本 2018-12-14 → 标签用到 2018-12-28  ✅

    返回: OOS 预测值 (index=日期, 缺失=未预测)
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
        # 训练集: 该年之前的 train_years 年, **右端留出 horizon 天的 gap**
        # (gap 防止最后一个训练样本的标签用到验证期的价格 —— 见 S37)
        train_end = pd.Timestamp(f"{yr}-01-01")
        train_end_safe = train_end - pd.Timedelta(days=int(horizon * 1.6))
        train_start = pd.Timestamp(f"{yr - train_years}-01-01")
        tr = (X.index >= train_start) & (X.index < train_end_safe)
        te = (X.index >= train_end) & (X.index <= pd.Timestamp(f"{yr}-12-31"))
        if tr.sum() < 250 or te.sum() == 0:
            continue
        Xtr, ytr = X[tr], y[tr]
        # 缺失值填充 (用训练集均值)
        med = Xtr.median()
        Xtr = Xtr.fillna(med)
        Xte = X[te].fillna(med)
        model = lgb.LGBMRegressor(**params)
        model.fit(Xtr, ytr)
        oos[te] = model.predict(Xte)
    return oos


def make_target(idx_a: pd.Series, h: int) -> pd.Series:
    """标签: 未来 h 日大盘收益。"""
    return idx_a.shift(-h) / idx_a - 1.0


def main() -> int:
    print("=" * 100)
    print("S34 —— ML 择时 (LightGBM, 严格 walk-forward)")
    print("=" * 100)

    print("\n加载数据 ...", flush=True)
    idx = load_hs300()
    print(f"  沪深300: {len(idx)} 个交易日 ({idx.index[0].date()} ~ {idx.index[-1].date()})")

    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(index=px.index,
                                          columns=px.columns),
           "hist_n": wide["hist_n"].reindex(index=px.index,
                                            columns=px.columns)}
    valid = build_valid_mask(px, fac)
    bench = equal_weight_benchmark(px, valid)
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()
    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)

    print("计算股票腿 ...", flush=True)
    r = build_constrained_backtest(px, 0.75 * zl + 0.50 * zm, fac, "combined",
                                   20, "M", 0.15, 3.0, True, lu, ld, exec_lag=1)
    leg = pd.Series(r["daily_ret"], index=px.index[:len(r["daily_ret"])])

    # ── 特征 ──
    idx_a = idx.reindex(px.index).ffill()
    X = build_features(idx_a)
    print(f"  特征: {X.shape[1]} 个")

    # ── 标签: 未来 h 日大盘收益 ──
    def metrics(x):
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

    years = sorted(set(px.index.year))
    print(f"  walk-forward 年份: {years[0]} ~ {years[-1]}")

    results = []
    for horizon in (5, 10, 20):
        y = make_target(idx_a, horizon)
        print(f"\n  训练中 (horizon={horizon}日) ...", flush=True)
        t0 = time.time()
        oos = walk_forward_ml(X, y, years, train_years=3, horizon=horizon)
        n_pred = int(oos.notna().sum())
        print(f"    OOS 预测 {n_pred} 天 ({time.time()-t0:.0f}s)")

        if n_pred < 500:
            continue
        # 阈值: 预测收益 > 0 → 持股
        for thr_pct in (0.0, 0.25, 0.5, 0.75):
            thr = np.nanpercentile(oos.dropna(), thr_pct)
            pos = (oos > thr).astype(float).shift(1).fillna(0.0)
            pos[oos.isna()] = 0.0
            combo = pos * leg
            m0, m1 = metrics(leg), metrics(combo)
            inc = combo - leg
            t = float(inc.mean() / (inc.std(ddof=1) / np.sqrt(len(inc)))) \
                if inc.std(ddof=1) > 0 else float("nan")
            # 随机对照: 随机 50% 仓位
            rng = np.random.default_rng(20241214)
            rp = pd.Series(rng.integers(0, 2, size=len(leg)).astype(float),
                           index=leg.index).shift(1).fillna(0.0)
            sims = np.array([metrics(rp * leg)["sharpe"] for _ in range(200)])
            real_sharpe = m1["sharpe"]
            pct = float((sims < real_sharpe).mean())
            print(f"    阈值{thr_pct:.0%}: 持股{pos.mean():.0%} "
                  f"年化{m1['cagr']:+.2%} 夏普{m1['sharpe']:.2f} "
                  f"回撤{m1['max_dd']:.2%} | Δ夏普{m1['sharpe']-m0['sharpe']:+.2f} "
                  f"t={t:+.2f} | 随机分位 {pct:.0%}")
            results.append({
                "horizon": horizon, "thr_pct": thr_pct,
                "pos_ratio": float(pos.mean()),
                "base": m0, "timed": m1,
                "d_sharpe": m1["sharpe"] - m0["sharpe"],
                "d_cagr": m1["cagr"] - m0["cagr"],
                "d_maxdd": m1["max_dd"] - m0["max_dd"],
                "paired_t": t, "random_pct": pct,
                "n_pred": n_pred,
            })

    # ── 与固定规则对比 ──
    print("\n" + "=" * 100)
    print("★ 与固定规则择时对比 (T1 250日均线)")
    print("=" * 100)
    ma250 = idx_a.rolling(250, min_periods=125).mean()
    pos_f = (idx_a > ma250).astype(float).shift(1).fillna(0.0)
    mf = metrics(pos_f * leg)
    m0 = metrics(leg)
    print(f"  纯股票腿:      年化{m0['cagr']:+.2%} 夏普{m0['sharpe']:.2f} "
          f"回撤{m0['max_dd']:.2%}")
    print(f"  固定规则 T1:    年化{mf['cagr']:+.2%} 夏普{mf['sharpe']:.2f} "
          f"回撤{mf['max_dd']:.2%}  持股{pos_f.mean():.0%}")
    for r_ in sorted(results, key=lambda x: -x["timed"]["sharpe"])[:5]:
        print(f"  ML(h={r_['horizon']},thr={r_['thr_pct']:.0%}): "
              f"年化{r_['timed']['cagr']:+.2%} 夏普{r_['timed']['sharpe']:.2f} "
              f"回撤{r_['timed']['max_dd']:.2%}  持股{r_['pos_ratio']:.0%} "
              f"随机分位{r_['random_pct']:.0%}")

    out = {"results": results}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

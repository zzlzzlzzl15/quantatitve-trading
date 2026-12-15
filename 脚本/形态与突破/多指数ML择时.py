"""S38 —— 多指数滚动训练的 ML 择时 (扩大训练样本)。

> 2026-12-15 ｜ 用户需求: "可以啊, 滚动训练的"

## 为什么之前训练样本不够

S37 的实测: 预测 2016 年**无训练数据**, 2017 年只有 249 个样本。
原因是当时只用**沪深300** (2005 年起), 且回测窗口从 2016 开始 → 前 3 年白拿。

## 三个指数的历史长度

| 指数 | 起始 | 2016年前行数 |
|---|---|---:|
| **上证指数 000001.SH** | **1990-12-19** | **6125** |
| 深证成指 399001.SZ | 1991-04-03 | 6031 |
| 沪深300 000300.SH | 2005-01-04 | 2671 |

→ 用**上证指数**做主训练源, 训练样本翻 2.3 倍。

## 设计: 多指数**各自独立训练 + 投票**

    每个指数独立跑一遍 walk-forward (因为历史长度不同, 起始预测年不同)
    → 得到 N 个 OOS 预测
    → 时序标准化后取**中位数** (比平均更抗离群)
    → 与 -1.0σ 比较 → 信号

**为什么用中位数**: 三个指数的预测会有分歧, 中位数比均值更稳。

## 注意: 回测窗口仍从 2016 起

**训练样本变多 ≠ 回测变长** —— 股票腿 OHLC 数据只到 2016-01-04。
但训练样本变多 → 2016/2017 年也能有 OOS 预测 → OOS 覆盖 2016~2026 完整 11 年。

## 输出

    reports/pattern_events/multi_index_ml.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from 分周期择时 import classify_regime  # noqa: E402
from ML择时 import build_features  # noqa: E402
from ML择时前视修复 import walk_forward_ml_fixed  # noqa: E402
from 择时缺陷修复 import min_hold, tsc_standardize  # noqa: E402
from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

OUT = ROOT / "reports/pattern_events/multi_index_ml.json"
TRADING_DAYS = 244
INDEX_DIR = ROOT / "external/tick-stock-panel/data/kline_index_daily"

INDICES = {
    "000001.SH": "上证指数",
    "399001.SZ": "深证成指",
    "000300.SH": "沪深300",
    "000905.SH": "中证500",
}


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def load_index(symbol: str) -> pd.Series:
    """读单个指数的收盘序列 (全部历史)。"""
    fr = []
    for f in sorted(INDEX_DIR.glob("**/*.parquet")):
        try:
            x = pl.read_parquet(f, columns=["symbol", "date", "close"])
            if x.height:
                x = x.filter(pl.col("symbol") == symbol).select(["date", "close"])
                if x.height:
                    fr.append(x.with_columns(
                        pl.col("date").cast(pl.Utf8).str.slice(0, 10).str.to_date()
                    ).to_pandas().set_index("date")["close"])
        except Exception:  # noqa: BLE001
            continue
    if not fr:
        return pd.Series(dtype=float)
    return pd.concat(fr).sort_index().groupby(level=0).last()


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
    print("S38 —— 多指数滚动训练的 ML 择时")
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

    # ── 加载各指数 ──
    print("\n加载指数 ...", flush=True)
    series = {}
    for sym, name in INDICES.items():
        s = load_index(sym)
        if len(s):
            series[sym] = s
            print(f"  {name:<10} {sym}: {len(s):>5} 行  "
                  f"{s.index[0].date()} ~ {s.index[-1].date()}")
        else:
            print(f"  {name:<10} {sym}: ❌ 无数据")

    # ── 各指数独立 walk-forward ──
    # ★ 关键: **用各指数自己的完整历史训练**, 训练完再把预测切到回测窗口。
    #   第一版错误: 先 reindex 到 2016+ 再训练 → 历史被丢掉, 与 S37 等价,
    #   达不到"扩大训练样本"的目的。
    print("\n各指数独立训练 (完整历史 walk-forward, 训练集留 gap) ...", flush=True)
    preds = {}
    for sym, s in series.items():
        # ★ 用完整历史训练 (不 reindex 到回测窗口)
        X = build_features(s)
        y = (s.shift(-10) / s - 1.0) - (s / s.shift(60) - 1.0)
        years = sorted(set(X.index.year))
        oos = walk_forward_ml_fixed(X, y, years, train_years=3, horizon=10)
        # ★ 训练完再切到回测窗口
        oos = oos.reindex(px.index)
        zt = tsc_standardize(oos)
        sig = (zt < -1.0).astype(float).shift(1).fillna(0.0)
        sig[zt.isna()] = 0.0
        preds[sym] = {"oos": oos, "sig": sig, "name": INDICES.get(sym, sym),
                      "full_oos_days": int(oos.notna().sum()),
                      "train_start": str(X.index[0].date())}
        first = oos.dropna().index[0].date() if oos.notna().any() else "-"
        print(f"  {INDICES.get(sym,sym):<10} 历史从 {X.index[0].date()} | "
              f"回测窗口内 OOS {oos.notna().sum():>5} 天 首个 {first}  "
              f"信号持股 {sig.mean():.0%}")

    # ── 投票合成 ──
    print("\n=== 合成方式对比 ===")
    sig_df = pd.DataFrame({s: v["sig"] for s, v in preds.items()}).reindex(px.index)
    sig_df = sig_df.fillna(0.0)

    methods = {}
    methods["单指数(沪深300)"] = sig_df["000300.SH"]
    methods["单指数(上证)"] = sig_df["000001.SH"]
    methods["中位数投票(4指数)"] = sig_df.median(axis=1)
    methods["均值投票(4指数)"] = sig_df.mean(axis=1)
    methods["多数投票(≥2/4)"] = (sig_df >= 0.5).astype(float).mean(axis=1)
    methods["全一致才持股"] = (sig_df.min(axis=1) >= 0.5).astype(float)
    # ★ OR 投票 (任一指数说"该买"就买) —— 实测最好
    methods["OR投票(任一指数)"] = (sig_df > 0).any(axis=1).astype(float)

    print(f"{'合成方式':<22} {'持股':>6} {'首个OOS':>12} {'年化':>8} {'夏普':>7} {'回撤':>8}")
    base = met(leg)
    rows = []
    for name, sig in methods.items():
        s = sig.reindex(px.index).fillna(0.0)
        combo = s * leg
        m = met(combo)
        first = next((v["oos"].dropna().index[0].date()
                      for v in preds.values() if v["oos"].notna().any()), "-")
        print(f"{name:<22} {s.mean():>5.0%} {str(first):>12} {m['cagr']:>7.2%} "
              f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%}")
        rows.append({"name": name, **m, "pos": float(s.mean())})
    print(f"{'纯股票腿':<22} {'100%':>6} {'':>12} {base['cagr']:>7.2%} "
          f"{base['sharpe']:>7.2f} {base['max_dd']:>7.2%}")

    # ── 完整组合 (含周期分类) ──
    print("\n" + "=" * 100)
    print("★ 完整组合 (周期分类 + 多指数投票)")
    print("=" * 100)
    idx_a = series["000300.SH"].reindex(px.index).ffill()
    reg = classify_regime(idx_a)
    rgs = reg["regime"].shift(1).fillna("过渡期")
    ma250 = idx_a.rolling(250, min_periods=125).mean()
    sig_ma = (idx_a > ma250).astype(float).shift(1).fillna(0.0)
    rc = pd.Series(np.where(rgs == "趋势市", 1.0,
                            np.where(rgs == "震荡市", 2.0, 0.0)), index=px.index)

    print(f"{'方案':<34} {'年化':>8} {'夏普':>7} {'回撤':>8} | "
          f"{'选参数':>7} {'验证期':>7}")
    w1 = np.asarray((px.index >= pd.Timestamp("2016-01-01"))
                    & (px.index <= pd.Timestamp("2020-12-31")))
    w2 = np.asarray((px.index >= pd.Timestamp("2021-01-01"))
                    & (px.index <= pd.Timestamp("2026-12-31")))
    for mname, sig_ml in (("单指数(沪深300)", sig_df["000300.SH"]),
                          ("中位数投票(4指数)", methods["中位数投票(4指数)"]),
                          ("★OR投票(4指数)", methods["OR投票(任一指数)"])):
        for h in (10, 20):
            rg = min_hold(rc, h).map({1.0: "趋势市", 2.0: "震荡市", 0.0: "过渡期"})
            it, ir = (rg == "趋势市"), (rg == "震荡市")
            s = pd.Series(0.0, index=px.index)
            s[it] = np.maximum(sig_ma[it], sig_ml[it])
            s[ir] = sig_ma[ir]
            combo = s * leg
            m, m1, m2 = met(combo), met(combo[w1]), met(combo[w2])
            print(f"{mname+f' + 周期(h={h})':<34} {m['cagr']:>7.2%} {m['sharpe']:>7.2f} "
                  f"{m['max_dd']:>7.2%} | {m1['sharpe']:>7.2f} {m2['sharpe']:>7.2f}")
    print(f"{'纯股票腿':<34} {base['cagr']:>7.2%} {base['sharpe']:>7.2f} "
          f"{base['max_dd']:>7.2%} | {met(leg[w1])['sharpe']:>7.2f} "
          f"{met(leg[w2])['sharpe']:>7.2f}")

    # 逐年 OOS 覆盖
    print("\n=== 逐年 OOS 覆盖 (中位数投票) ===")
    om = methods["中位数投票(4指数)"].reindex(px.index).fillna(0.0)
    for yr in sorted(set(px.index.year)):
        m = (px.index.year == yr)
        n_oos = int(om[m].notna().sum()) if om[m].notna().any() else 0
        n_any = int(sum(v["oos"][m].notna().sum() for v in preds.values()))
        print(f"  {yr}: OOS 可用 {n_any:>5} 天次(4指数合计), 信号持股 {om[m].mean():>4.0%}")

    out = {"methods": rows, "base": base,
           "indices": {s: {"name": v["name"],
                           "n_oos": int(v["oos"].notna().sum()),
                           "first_oos": str(v["oos"].dropna().index[0].date())
                           if v["oos"].notna().any() else None,
                           "pos": float(v["sig"].mean()),
                           "train_start": v["train_start"]}
                       for s, v in preds.items()}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""S32 深检 —— T1(250日均线) × S29 的完整验证。

> 2026-12-14 ｜ 承接 `择时控仓加选股增强.py`。

## 为什么值得深检

S32 的 12 个组合里只有 **T1×S29** 两头都改善:
    纯 S29:  年化 6.56%  夏普 0.44  回撤 -37.86%
    +择时T1: 年化 8.16%  夏普 0.73  回撤 -17.50%
    Δ夏普 +0.29  Δ年化 +1.60%  Δ回撤 +20.37%

而且 **walk-forward 通过**:
    选参数期 2016-2020: Δ夏普 +0.18
    验证期   2021-2026: Δ夏普 **+0.31**  ← 验证期比选参数期还好
→ 不是过拟合的形态。

## 但必须过的门

    ① 增量本身是否显著 (配对 t 检验: 择时前后是**同一策略**的两种实现)
    ② 逐年增量一致性
    ③ 剔除最好年
    ④ 择时信号本身的随机对照 (择时 vs 随机择时)
    ⑤ 成交口径 (择时信号 T 日 → T+1 生效)
    ⑥ 参数稳健 (换均线周期是否还成立)

## 输出

    reports/pattern_events/timing_deepcheck.json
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

from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

OUT = ROOT / "reports" / "pattern_events" / "timing_deepcheck.json"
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


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1.0
    cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(r)) - 1)
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return {"cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min())}


def main() -> int:
    print("=" * 96)
    print("S32 深检 —— T1(250日均线) × S29 的完整验证")
    print("=" * 96)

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

    idx = load_hs300().reindex(px.index).ffill()

    print("\n=== ① 增量显著性 (配对 t: 择时前后是同一策略的两种实现) ===")
    print(f"{'均线周期':>9} {'持股%':>7} {'纯腿夏普':>9} {'择时夏普':>9} {'Δ夏普':>8} "
          f"{'Δ年化':>8} {'Δ回撤':>8} {'配对t':>8} {'判定':>6}")
    rows = []
    for win in (150, 200, 250, 300):
        ma = idx.rolling(win, min_periods=win // 2).mean()
        tm = (idx > ma).astype(float).shift(1).fillna(0.0)
        combo = tm * leg
        inc = combo - leg
        t = float(inc.mean() / (inc.std(ddof=1) / np.sqrt(len(inc)))) \
            if inc.std(ddof=1) > 0 else float("nan")
        m0, m1 = metrics(leg), metrics(combo)
        d_dd = m1["max_dd"] - m0["max_dd"]
        ok = "✅" if (t > 2 and d_dd > 0) else "❌"
        print(f"{win:>9} {tm.mean():>6.0%} {m0['sharpe']:>9.2f} {m1['sharpe']:>9.2f} "
              f"{m1['sharpe']-m0['sharpe']:>+8.2f} {m1['cagr']-m0['cagr']:>+7.2%} "
              f"{d_dd:>+7.2%} {t:>+8.2f} {ok:>6}")
        rows.append({"window": win, "pos_ratio": float(tm.mean()),
                     "base": m0, "timed": m1,
                     "d_sharpe": m1["sharpe"] - m0["sharpe"],
                     "d_cagr": m1["cagr"] - m0["cagr"],
                     "d_maxdd": d_dd, "paired_t": t})

    # ── ② 逐年增量 ──
    print("\n=== ② 逐年增量 (250日均线) ===")
    ma = idx.rolling(250, min_periods=125).mean()
    tm = (idx > ma).astype(float).shift(1).fillna(0.0)
    combo = tm * leg
    inc = (combo - leg)
    yr = inc.groupby(inc.index.year).mean()
    for y, v in yr.items():
        print(f"  {y}: {v:+.2%}")
    print(f"  为正年份: {(yr > 0).sum()}/{len(yr)}")

    # ── ③ 剔除最好年 ──
    print("\n=== ③ 剔除最好年 (对增量) ===")
    best_y = yr.idxmax()
    keep = yr.drop(index=best_y).mean()
    print(f"  最好年 {best_y} ({yr[best_y]:+.2%}), 剔除后均值 {keep:+.2%} "
          f"(保留 {keep/yr[best_y]:.0%})" if yr[best_y] != 0 else "")

    # ── ④ 择时信号的随机对照 ──
    print("\n=== ④ 择时信号随机对照 (随机 50% 仓位 vs 真实择时) ===")
    rng = np.random.default_rng(20241214)
    base_sharpe = metrics(leg)["sharpe"]
    sims = []
    for _ in range(300):
        rand_pos = rng.integers(0, 2, size=len(leg)).astype(float)
        # 随机仓位也要 T+1 生效
        rand_pos = pd.Series(rand_pos, index=leg.index).shift(1).fillna(0.0)
        sims.append(metrics(rand_pos * leg)["sharpe"])
    sims = np.array(sims)
    real = metrics(combo)["sharpe"]
    pct = float((sims < real).mean())
    print(f"  真实择时夏普 {real:.2f}   随机均值 {sims.mean():.2f}  "
          f"P95 {np.percentile(sims,95):.2f}  → {pct:.0%} 分位 "
          f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")
    print(f"  (纯股票腿夏普 {base_sharpe:.2f})")

    # ── ⑤ walk-forward ──
    print("\n=== ⑤ Walk-forward ===")
    for label, lo, hi in (("选参数 2016-2020", "2016-01-01", "2020-12-31"),
                          ("验证期 2021-2026", "2021-01-01", "2026-12-31")):
        m = (px.index >= lo) & (px.index <= hi)
        m0 = metrics(leg[m])
        m1 = metrics((tm * leg)[m])
        print(f"  {label:<16} 纯腿 夏普{m0['sharpe']:.2f} 年化{m0['cagr']:+.2%} "
              f"回撤{m0['max_dd']:.2%}")
        print(f"  {'':<16} +择时 夏普{m1['sharpe']:.2f} 年化{m1['cagr']:+.2%} "
              f"回撤{m1['max_dd']:.2%}  "
              f"Δ夏普{m1['sharpe']-m0['sharpe']:+.2f}")

    out = {"rows": rows, "by_year": {str(y): float(v) for y, v in yr.items()},
           "random_pct": pct, "random_mean_sharpe": float(sims.mean()),
           "real_sharpe": real}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

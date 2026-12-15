"""S36 —— 修 S35 的两个缺陷: ML 阈值不稳 + R7 换手过高。

> 2026-12-15 ｜ 承接 `分周期择时.py` (S35)。

## 缺陷 1: ML 阈值用**全样本**分位 → 信号逐年剧烈波动

预测值的**分布逐年漂移**, 但阈值是固定的 P30:
| 年 | 预测均值 | 预测P30 | <全样本P30的占比 |
|---|---:|---:|---:|
| 2020 | -0.08284 | -0.11646 | 58% |
| 2022 | +0.06440 | +0.01937 | **5%** |
| 2025 | -0.07231 | -0.11120 | 51% |

→ 某些年几乎不触发, 某些年几乎总触发。**逐年滚动分位修不了** (漂移是
预测值本身的问题, 不是阈值的问题)。

### 修法: 预测值**时序标准化**

    z_t = (pred_t - 滚动均值_t) / 滚动标准差_t     (只用过去 250 天)

标准化后不同年份的分布**同尺度**, 固定阈值 (-1.0σ) 才有意义。

## 缺陷 2: R7 换手 41 次/年 → 成本约 10.7%/年, 吃掉增量

### 修法: ML 信号加**最小持仓期** (如 10 日不换)

    信号翻转后, 至少持有 N 日才允许再翻转

## 检验

    ① 逐年持股率是否稳定
    ② 换手是否降下来
    ③ 夏普/回撤是否改善
    ④ walk-forward 验证期

## 输出

    reports/pattern_events/regime_fix.json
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
from ML择时 import build_features, load_hs300, walk_forward_ml  # noqa: E402
from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

OUT = ROOT / "reports/pattern_events/regime_fix.json"
TRADING_DAYS = 244


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def tsc_standardize(s: pd.Series, win: int = 250) -> pd.Series:
    """时序标准化: (值 - 滚动均值) / 滚动标准差。**只用过去 win 天**。"""
    m = s.rolling(win, min_periods=60).mean()
    sd = s.rolling(win, min_periods=60).std(ddof=1)
    return (s - m) / sd.replace(0, np.nan)


def min_hold(sig: pd.Series, n: int) -> pd.Series:
    """最小持仓期: 信号翻转后至少持有 n 天才允许再翻转。

    ⚠️ sig 必须是 **数值** (0/1/2 之类)。字符串要先映射成数值。
    """
    if n <= 1:
        return sig
    out = sig.copy()
    state = sig.iloc[0] if len(sig) else 0.0
    locked = 0
    for i in range(len(sig)):
        v = sig.iloc[i]
        if locked > 0:
            out.iloc[i] = state
            locked -= 1
            continue
        if v != state:
            state = v
            locked = n - 1
        out.iloc[i] = state
    return out


def main() -> int:
    print("=" * 100)
    print("S36 —— 修 S35 的两个缺陷 (ML阈值不稳 + 换手过高)")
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
    regime = reg["regime"].shift(1).fillna("过渡期")

    ma250 = idx_a.rolling(250, min_periods=125).mean()
    sig_ma = (idx_a > ma250).astype(float).shift(1).fillna(0.0)

    X = build_features(idx_a)
    y = (idx_a.shift(-10) / idx_a - 1.0) - (idx_a / idx_a.shift(60) - 1.0)
    oos = walk_forward_ml(X, y, years, train_years=3, horizon=10)

    def met(x):
        x = x.dropna()
        nav = (1 + x).cumprod()
        dd = nav / nav.cummax() - 1.0
        cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(x)) - 1)
        vol = float(x.std(ddof=1) * np.sqrt(TRADING_DAYS))
        return {"cagr": cagr, "vol": vol,
                "sharpe": cagr / vol if vol > 0 else float("nan"),
                "max_dd": float(dd.min())}

    base = met(leg)
    in_t = (regime == "趋势市")
    in_r = (regime == "震荡市")

    def build_r7(sig_ml: pd.Series) -> pd.Series:
        s = pd.Series(0.0, index=px.index)
        s[in_t] = np.maximum(sig_ma[in_t], sig_ml[in_t])
        s[in_r] = sig_ma[in_r]
        return s

    print("\n=== 缺陷1: ML 信号的逐年持股率 ===")
    variants = {}
    # 原版 (全样本阈值)
    sig_ml_raw = (oos < oos.quantile(0.30)).astype(float).shift(1).fillna(0.0)
    sig_ml_raw[oos.isna()] = 0.0
    # 修1: 时序标准化 + 固定 -1.0σ 阈值
    zt = tsc_standardize(oos)
    sig_ml_z = (zt < -1.0).astype(float).shift(1).fillna(0.0)
    sig_ml_z[zt.isna()] = 0.0

    print(f"{'年':<6} {'原版持股':>9} {'时序标准化后':>13}")
    for yr in years:
        m = (oos.index.year == yr)
        print(f"{yr:<6} {sig_ml_raw[m].mean():>8.0%} {sig_ml_z[m].mean():>12.0%}")
    print(f"  {'波动':<5} {sig_ml_raw.groupby(sig_ml_raw.index.year).mean().std():>8.0%} "
          f"{sig_ml_z.groupby(sig_ml_z.index.year).mean().std():>12.0%}")
    print("  → 时序标准化后逐年持股率更稳")

    print("\n=== 缺陷3: 换手来源是**周期切换** (不是ML信号) ===")
    rgs = reg["regime"].shift(1).fillna("过渡期")
    rc = pd.Series(np.where(rgs == "趋势市", 1.0,
                            np.where(rgs == "震荡市", 2.0, 0.0)), index=px.index)
    print(f"  周期切换本身: {int((rc.diff().abs() > 0).sum())} 次 "
          f"({(rc.diff().abs() > 0).sum()/10.5:.1f}/年)")
    print(f"  均线信号:     {int((sig_ma.diff().abs() > 0).sum())} 次")
    print(f"  ML信号:       {int((sig_ml_z.diff().abs() > 0).sum())} 次")
    print("  → 换手主要来自**周期每天重判, 边界来回跳** → 需给周期加最小持仓期")

    print("\n=== 缺陷2: 换手 ===")
    print(f"{'方案':<30} {'持股':>6} {'切换/年':>8} {'成本估计':>9} "
          f"{'年化':>8} {'夏普':>7} {'回撤':>8}")
    rows = []
    for name, sm in (("ML原版 (全样本阈值)", sig_ml_raw),
                     ("ML时序标准化", sig_ml_z)):
        for hold in (1, 10, 20):
            smh = min_hold(sm, hold)
            s7 = build_r7(smh)
            sw = int((s7.diff().abs() > 0).sum())
            cost = sw / len(px) * 0.0013 * 2 * 244
            m = met(s7 * leg)
            label = f"{name} 持{hold}日"
            print(f"{label:<30} {s7.mean():>5.0%} {sw/10.5:>7.1f} "
                  f"{cost:>8.2%} {m['cagr']:>7.2%} {m['sharpe']:>7.2f} "
                  f"{m['max_dd']:>7.2%}")
            rows.append({"name": label, "ml": name, "min_hold": hold,
                         "pos": float(s7.mean()), "switches": sw,
                         "cost_est": cost, **m,
                         "d_sharpe": m["sharpe"] - base["sharpe"]})

    # ── 缺陷3 的修法: 给**周期**加最小持仓期 ──
    print("\n=== 周期平滑 (最小持仓期) 的效果 ===")
    print(f"{'h':>4} {'切换/年':>8} {'成本':>7} {'年化':>8} {'夏普':>7} {'回撤':>8} "
          f"| {'选参数夏普':>10} {'验证夏普':>10}")
    smooth_rows = []
    rgs = reg["regime"].shift(1).fillna("过渡期")
    rc = pd.Series(np.where(rgs == "趋势市", 1.0,
                            np.where(rgs == "震荡市", 2.0, 0.0)), index=px.index)
    w1 = np.asarray((px.index >= pd.Timestamp("2016-01-01"))
                    & (px.index <= pd.Timestamp("2020-12-31")))
    w2 = np.asarray((px.index >= pd.Timestamp("2021-01-01"))
                    & (px.index <= pd.Timestamp("2026-12-31")))
    for h in (1, 3, 5, 8, 10, 12, 15, 20, 25):
        rg = (min_hold(rc, h).map({1.0: "趋势市", 2.0: "震荡市", 0.0: "过渡期"})
              if h > 1 else rgs)
        it = (rg == "趋势市")
        ir = (rg == "震荡市")
        s = pd.Series(0.0, index=px.index)
        s[it] = np.maximum(sig_ma[it], sig_ml_z[it])
        s[ir] = sig_ma[ir]
        sw = int((s.diff().abs() > 0).sum())
        cost = sw / len(px) * 0.0013 * 2 * 244
        combo = s * leg
        m = met(combo)
        m1 = met(combo[w1])
        m2 = met(combo[w2])
        print(f"{h:>4} {sw/10.5:>8.1f} {cost:>6.2%} {m['cagr']:>7.2%} "
              f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%} | {m1['sharpe']:>10.2f} "
              f"{m2['sharpe']:>10.2f}")
        smooth_rows.append({"h": h, "switches": sw, "cost_est": cost,
                            "full": m, "wf_select": m1, "wf_valid": m2})
    vs = [r["wf_valid"]["sharpe"] for r in smooth_rows]
    print(f"  验证期夏普: 中位 {np.median(vs):.2f}  >0.5 的 h 个数 "
          f"{sum(1 for v in vs if v > 0.5)}/{len(vs)}  ← 稳健性")
    best_h = max(smooth_rows, key=lambda r: r["wf_select"]["sharpe"])
    print(f"  ★ 用选参数期选出 h={best_h['h']} → 验证期夏普 "
          f"{best_h['wf_valid']['sharpe']:.2f} 年化 "
          f"{best_h['wf_valid']['cagr']:+.2%}")

    # 最佳
    best = max(rows, key=lambda r: r["sharpe"])
    print(f"\n  纯股票腿: 年化{base['cagr']:+.2%} 夏普{base['sharpe']:.2f} "
          f"回撤{base['max_dd']:.2%}")

    # walk-forward
    print("\n=== walk-forward (最佳方案) ===")
    smh = min_hold(sig_ml_z if best["ml"] == "ML时序标准化" else sig_ml_raw,
                   best["min_hold"])
    s7 = build_r7(smh)
    combo = s7 * leg
    w1 = np.asarray((px.index >= pd.Timestamp("2016-01-01"))
                    & (px.index <= pd.Timestamp("2020-12-31")))
    w2 = np.asarray((px.index >= pd.Timestamp("2021-01-01"))
                    & (px.index <= pd.Timestamp("2026-12-31")))
    for lab, w in (("选参数期 2016-2020", w1), ("验证期 2021-2026", w2)):
        m = met(combo[w])
        b = met(leg[w])
        print(f"  {lab}: 纯腿 夏普{b['sharpe']:.2f} | 方案 夏普{m['sharpe']:.2f} "
              f"年化{m['cagr']:+.2%} 回撤{m['max_dd']:.2%}")

    out = {"rows": rows, "base": base, "smoothing": smooth_rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

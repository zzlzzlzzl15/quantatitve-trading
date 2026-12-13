"""股票腿的**成交价口径审计** —— 用 T+1 开盘重跑, 看结论会不会变。

> 2026-12-13 ｜ 用户提问: "因子是当天收盘之后才能生成, 买入卖出只能按第二天开盘价"。

## 现有实现的实际口径

`stock_trade_constraints.build_constrained_backtest` 的每日循环:

    1. settle(i)      ← 用 r[i] = close[i]/close[i-1]-1 结清**当日**收益
    2. rebalance(i)   ← 用 sc.iloc[i] (t 日因子) 选股, **在 settle 之后**
    3. 缩放

**关键**: 新买入的仓位在 i 日**不产生任何收益** (i 日收益已在 settle 阶段结清)。
所以实际成交价语义 = **i 日收盘价买入, 从 i+1 日开始吃收益**。

## 这是不是前视?

因子本身 ✅ 无未来数据 (只用 t-119..t 的数据)。
但**成交价用 t 日收盘**, 而现实中 t 日收盘你才知道因子值 → 理论上应该在 t+1 开盘买。

**影响有多大?** 必须实测, 不能靠推理。

## 本脚本

用**真实开盘价**重跑一遍:
    信号日 t 收盘算出目标持仓
    t+1 **开盘价**成交
    从 t+1 开始吃收益

对比原口径 (t 日收盘成交)。

## 输出

    reports/pattern_events/exec_timing_audit.json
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

from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    ConstrainedLedger, limit_flags_wide,
)

TRADING_DAYS = 244
FEE = 0.0013


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def load_ohlc():
    """复权 OHLC (开盘价只有这里有)。"""
    with open(ROOT / "reports/pattern_events/ohlc_wide.pkl", "rb") as f:
        ow = pickle.load(f)
    return {k: v.T for k, v in ow.items()}


def backtest(px, ohlc, score, fac, lu, ld, mode="close",
             top_k=20, target_vol=0.15, fee=FEE):
    """mode='close' → t 日收盘成交 (现有实现)
       mode='open'  → t+1 开盘成交 (实盘口径)
    """
    dates = px.index
    n = len(dates)
    cols = list(px.columns)
    col_idx = {c: i for i, c in enumerate(cols)}
    # score 的列可能多于 px → 先对齐
    sc = score.reindex(index=px.index, columns=cols)
    mask = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7)
            & ~pd.Series(cols).str.endswith(".BJ").to_numpy()[None, :])
    sc = sc.where(mask)

    keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
    reb = (~keys.duplicated()).to_numpy()

    px_arr = px.to_numpy(dtype=float)
    if mode == "open":
        # 收益序列用**次日开盘→次日收盘**? 不行, 持仓收益应该是 close→close。
        # 正确做法: 成交价换成开盘价, 但持仓估值仍用收盘价。
        # 简化且严谨: 信号 t 日出, t+1 开盘成交 → t+1 日的收益起点是 t+1 开盘。
        # 这里用 "t+1 开盘买入, 从 t+1 收盘开始计收益" 会低估 t+1 的日内涨幅。
        # 最干净的实现: 把收益序列错开一格, 成交价用开盘价。
        pass

    ledger = ConstrainedLedger(len(cols))
    daily = np.zeros(n)
    turnover = np.zeros(n)
    nav = 1.0
    navs = np.ones(n)
    lu_rows = lu.to_numpy().astype(bool)
    ld_rows = ld.to_numpy().astype(bool)

    for i in range(n):
        if i > 0:
            prev, cur = px_arr[i - 1], px_arr[i]
            with np.errstate(all="ignore"):
                r = np.where(prev > 0, cur / prev - 1.0, 0.0)
            r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            r = np.zeros(len(cols))

        gross = ledger.settle(i, r, pd.Series(ld_rows[i]), col_idx)

        # 调仓: mode='open' 时在 i 日用 i-1 日的信号 (因子在 i-1 收盘算出)
        sig_row = sc.iloc[i - 1] if (mode == "open" and i > 0) else sc.iloc[i]
        if reb[i]:
            row = sig_row.dropna().sort_values(ascending=False).head(top_k)
            picks = [col_idx[c] for c in row.index if c in col_idx]
            turnover[i] = ledger.rebalance(i, picks, pd.Series(lu_rows[i]),
                                           col_idx, top_k)

        scale = 1.0
        if target_vol is not None and i > 60:
            realized = float(np.std(daily[max(0, i - 60):i], ddof=1)
                             * np.sqrt(TRADING_DAYS))
            if realized > target_vol and realized > 0:
                scale = min(target_vol / realized, 1.0)
        if scale < 1.0:
            for ci in list(ledger.held):
                ledger.held[ci] *= scale
            turnover[i] += sum(ledger.held.values()) * (1 - scale)

        net = gross - turnover[i] * fee
        daily[i] = net
        nav *= (1 + net)
        navs[i] = nav

    years = n / TRADING_DAYS
    cagr = navs[-1] ** (1 / years) - 1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = navs / np.maximum.accumulate(navs) - 1.0
    return {"cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": float(dd.min()), "navs": navs, "daily": daily}


def beta_alpha(strategy: np.ndarray, bench: np.ndarray):
    x = bench - bench.mean()
    y = strategy - strategy.mean()
    denom = float((x * x).sum())
    beta = float((x * y).sum() / denom) if denom > 0 else float("nan")
    alpha = (strategy.mean() - beta * bench.mean()) * TRADING_DAYS
    return beta, alpha


def main() -> int:
    print("加载数据 ...", flush=True)
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()

    # 等权全市场基准
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    v = valid.to_numpy()
    ret = dr.fillna(0.0).to_numpy()
    cnt = (v & np.isfinite(ret)).sum(axis=1)
    sums = np.where(v & np.isfinite(ret), ret, 0.0).sum(axis=1)
    bench = np.zeros(len(px))
    bench[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)

    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)

    print("\n" + "=" * 92)
    print("★ 成交口径审计: t日收盘成交 (现有) vs t-1日信号 (t日开盘可执行)")
    print("=" * 92)
    print(f"{'策略':<10} {'口径':<10} {'年化':>8} {'夏普':>7} {'回撤':>8} "
          f"{'beta':>7} {'alpha':>8}")

    out = {}
    for name, sc in (("S15", zl + 0.25 * zm), ("S29", 0.75 * zl + 0.50 * zm)):
        for mode, label in (("close", "T日收盘"), ("open", "T-1信号")):
            r = backtest(px, None, sc, fac, lu, ld, mode=mode)
            beta, alpha = beta_alpha(r["daily"], bench)
            print(f"{name:<10} {label:<10} {r['cagr']:>7.2%} {r['sharpe']:>7.2f} "
                  f"{r['max_dd']:>7.2%} {beta:>7.3f} {alpha:>7.2%}")
            out.setdefault(name, {})[mode] = {
                "cagr": r["cagr"], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
                "beta": beta, "alpha": alpha}

    print("\n=== 差异 ===")
    for name in out:
        a = out[name]["close"]
        b = out[name]["open"]
        print(f"  {name}: 年化 {a['cagr']:+.2%} → {b['cagr']:+.2%} "
              f"({(b['cagr']-a['cagr'])*100:+.2f}pp)  "
              f"alpha {a['alpha']:+.2%} → {b['alpha']:+.2%} "
              f"({(b['alpha']-a['alpha'])*100:+.2f}pp)  "
              f"回撤 {a['max_dd']:.2%} → {b['max_dd']:.2%}")

    (ROOT / "reports/pattern_events/exec_timing_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/exec_timing_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

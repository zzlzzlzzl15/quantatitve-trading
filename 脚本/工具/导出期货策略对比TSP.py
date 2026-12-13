"""把**期货腿与三腿组合**的净值曲线加进 TSP 的策略对比表。

> 2026-12-13 ｜ 现有 `ext_strategy_nav` 12 条曲线里**一条期货策略都没有** ——
> 而本仓最好的结果 (期货腿 37.43%/-9.81%) 恰恰是期货腿。

## 为什么必须补

`ext_strategy_nav` 的 12 条曲线:
    三层框架 (6) / 轮动 (2) / qlib ML (3) / 基准 (1)
→ **全部是股票策略**。期货腿、三腿组合、S29 新股票腿都不在里面。

这让"曲线对比"页面**看不到本仓真正的最优方案**。

## 新增的曲线

| 曲线 | 区间 | 说明 |
|---|---|---|
| **期货·商品46 (15万/12%)** | 2010-2026 | **主方案**, 年化 37.43%(2019+) / -9.81% |
| **期货·商品46 (全样本)** | 2010-2026 | 诚实口径: 23.81% / -16.73% |
| **三腿·期货70+新股票腿10+ETF20** | 2019-2026 | 年化/回撤比 4.08 (最高) |
| **三腿·期货70+S15股票腿10+ETF20** | 2019-2026 | 新旧股票腿对比 |
| **股票·S29 低波0.75+动量0.50** | 2016-2026 | 新股票腿 (alpha+7.43%) |
| **股票·S15 低波1.0+动量0.25** | 2016-2026 | 基线对比 |

## ⚠️ 区间警告必须带上

期货腿全样本 2010-2026 里 2011/2012/2015/2016 回撤突破 -10%,
而三腿与新股票腿只有 2019+ (ETF 数据从 2019 才有)。
**跨区间比净值曲线是误导的** —— 页面已有「各自区间/共同区间」两种视图。

## 用法

    .venv/bin/python 脚本/工具/导出期货策略对比TSP.py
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

TSP_DATA = ROOT / "external" / "tick-stock-panel" / "data"
OUT_NAV = TSP_DATA / "ext_data" / "ext_strategy_nav"
OUT_MET = TSP_DATA / "ext_data" / "ext_strategy_metrics"
OUT_DIR = ROOT / "reports" / "pattern_events" / "nav_curves"

TRADING_DAYS = 244


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def to_nav(daily: pd.Series) -> pd.DataFrame:
    """日收益 → 净值 + 回撤。"""
    d = daily.dropna()
    nav = (1 + d).cumprod()
    dd = nav / nav.cummax() - 1.0
    return pd.DataFrame({"date": d.index, "nav": nav.to_numpy(),
                         "drawdown": dd.to_numpy()})


# ───────────────────────── 各条曲线 ─────────────────────────


def stock_leg_curves() -> dict:
    """股票腿: S15 基线 vs S29 新候选 (2016+)。"""
    from quantlab.patterns.stock_trade_constraints import (
        build_constrained_backtest, limit_flags_wide,
    )
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()
    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)
    out = {}
    for name, sc in (("股票·S15 低波1.0+动量0.25", zl + 0.25 * zm),
                      ("股票·S29 低波0.75+动量0.50", 0.75 * zl + 0.50 * zm)):
        # ⚠️ exec_lag=1 (默认): T日信号 → T+1 执行 (现实可执行口径)
        r = build_constrained_backtest(px, sc, fac, "combined", 20, "M",
                                       0.15, 3.0, True, lu, ld, exec_lag=1)
        out[name] = to_nav(pd.Series(r["daily_ret"],
                                     index=px.index[:len(r["daily_ret"])]))
    return out


def futures_curves() -> dict:
    """期货腿: 全样本 (2010+) 与 2019+ 两个口径。"""
    import polars as pl
    from quantlab.futures.futures_backtest import Portfolio
    from quantlab.futures.futures_signals import SignalEngine
    from quantlab.patterns.futures_smallcap_screen import (
        build_adv, load_liquidity,
    )
    from quantlab.patterns.futures_volume_integration import build_weighted_signal
    from quantlab.patterns.可负担组合测算 import affordable_set
    from 低保证金品种池测算 import load_prices

    adv = build_adv(load_liquidity())
    pxs = load_prices()
    comm = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    aff, _ = affordable_set(comm, pxs, 150_000, 0.12, 10)

    def run(start):
        eng = SignalEngine(universe_filter=aff)
        eng.ret = np.log(eng.close).diff()
        for a in ("volume", "roll_yield", "term_slope", "basis_rate",
                  "carry_daily", "carry_event"):
            setattr(eng, a, getattr(eng, a).reindex(
                index=eng.close.index, columns=eng.close.columns))
        if start:
            idx = eng.close.index >= start
            eng.close = eng.close.loc[idx]
            eng.ret = np.log(eng.close).diff()
            for a in ("volume", "roll_yield", "term_slope", "basis_rate",
                      "carry_daily", "carry_event"):
                setattr(eng, a, getattr(eng, a).reindex(
                    index=eng.close.index, columns=eng.close.columns))
        sigs = build_weighted_signal(eng, eng.build_all(), vol_adj=True,
                                    vol_quant=0.85)
        pf = Portfolio(eng, target_vol=0.12, rebalance="D", cost_bps=3.0)
        return pf.run(sigs)["net"].dropna()

    return {
        "期货·商品46 (全样本)": to_nav(run(None)),
        "期货·商品46 (2019+)": to_nav(run("2019-01-01")),
    }


def combo_curves() -> dict:
    """三腿组合: 新股票腿 vs S15 股票腿 (2019+)。"""
    from 期货四腿组合 import load_etf_leg
    from 四腿组合验证 import futures_leg, stock_leg
    from quantlab.patterns.stock_trade_constraints import limit_flags_wide

    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()
    s15 = stock_leg("S15", px, fac, lu, ld, dr)
    snew = stock_leg("NEW", px, fac, lu, ld, dr)

    import polars as pl
    from quantlab.patterns.futures_smallcap_screen import build_adv, load_liquidity
    from quantlab.patterns.可负担组合测算 import affordable_set
    from 低保证金品种池测算 import load_prices
    adv = build_adv(load_liquidity())
    pxs = load_prices()
    comm = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    aff, _ = affordable_set(comm, pxs, 150_000, 0.12, 10)
    fut, _ = futures_leg(aff, 0.12, "2019-01-01")
    etf = load_etf_leg()

    common = snew.index.intersection(fut.index).intersection(etf.index)
    out = {}
    for name, sleg in (("三腿·期货70+新股票腿10+ETF20", snew),
                       ("三腿·期货70+S15股票腿10+ETF20", s15)):
        blend = (sleg[common] * 0.10 + fut[common] * 0.70
                 + etf[common] * 0.20)
        out[name] = to_nav(blend)
    return out


# ───────────────────────── 指标 ─────────────────────────


def metrics(df: pd.DataFrame, per_year: float = 252.0) -> dict:
    v = df["nav"].to_numpy()
    d = df["date"]
    n = len(v)
    if n < 2:
        return {}
    rets = v[1:] / v[:-1] - 1
    total = v[-1] / v[0] - 1
    days = (d.iloc[-1] - d.iloc[0]).days
    years = days / 365.25 if days > 0 else n / per_year
    ann = (v[-1] / v[0]) ** (1 / years) - 1 if years > 0 and v[-1] > 0 else float("nan")
    mean = rets.mean()
    sd = rets.std(ddof=1)
    vol = sd * np.sqrt(per_year)
    sharpe = mean / sd * np.sqrt(per_year) if sd > 0 else float("nan")
    mdd = float((v / np.maximum.accumulate(v) - 1).min())
    return {"total": float(total), "ann": float(ann), "vol": float(vol),
            "sharpe": float(sharpe), "mdd": mdd, "n_days": int(n),
            "start": d.iloc[0], "end": d.iloc[-1], "per_year": per_year}


# ───────────────────────── 主流程 ─────────────────────────


def main() -> int:
    print("生成曲线 ...", flush=True)
    curves: dict[str, pd.DataFrame] = {}
    curves.update(stock_leg_curves())
    print("  股票腿 ✓", flush=True)
    curves.update(futures_curves())
    print("  期货腿 ✓", flush=True)
    curves.update(combo_curves())
    print("  三腿组合 ✓", flush=True)

    # 口径警告
    notes = {
        "期货·商品46 (全样本)": "⚠ 全样本含2011/2012/2015/2016回撤破-10%, 年化仅23.81%",
        "期货·商品46 (2019+)": "主方案: 15万+目标波动12%, 年化37.43%/回撤-9.81%",
        "三腿·期货70+新股票腿10+ETF20": "年化/回撤比4.08 (本仓最高); ETF数据从2019起",
        "三腿·期货70+S15股票腿10+ETF20": "新旧股票腿对照; ETF数据从2019起",
        "股票·S15 低波1.0+动量0.25": "alpha+5.30%, beta0.196, 随机对照100%分位 (T+1口径)",
        "股票·S29 低波0.75+动量0.50": "alpha+5.43%, beta0.371, 随机对照100%分位 (T+1口径)",
    }
    categories = {
        "期货·商品46 (全样本)": "期货",
        "期货·商品46 (2019+)": "期货",
        "三腿·期货70+新股票腿10+ETF20": "三腿组合",
        "三腿·期货70+S15股票腿10+ETF20": "三腿组合",
        "股票·S15 低波1.0+动量0.25": "股票腿",
        "股票·S29 低波0.75+动量0.50": "股票腿",
    }

    # ── 写 nav 表 (追加到现有) ──
    nav_path = OUT_NAV / "part.parquet"
    old_nav = pl.read_parquet(nav_path)
    new_rows = []
    for name, df in curves.items():
        for r in df.itertuples():
            new_rows.append({"策略": name, "分类": categories[name],
                             "日期": r.date, "nav": r.nav,
                             "drawdown": r.drawdown, "口径": notes[name]})
    new_df = pl.DataFrame(new_rows)
    # 去掉同名的旧行 (幂等)
    keep = old_nav.filter(~pl.col("策略").is_in(list(curves.keys())))
    merged = pl.concat([keep, new_df], how="vertical_relaxed")
    merged = merged.with_columns(pl.col("日期").cast(pl.Date))
    merged.write_parquet(nav_path)
    print(f"\n✓ nav 表: {old_nav.height} → {merged.height} 行 "
          f"({len(curves)} 条新曲线)")

    # ── 写 metrics 表 (追加/更新) ──
    met_path = OUT_MET / "part.parquet"
    old_met = pl.read_parquet(met_path)
    print(f"\n=== 新增策略指标 ===")
    new_met_rows = []
    for name, df in curves.items():
        m = metrics(df)
        if not m:
            continue
        new_met_rows.append({
            "策略": name, "分类": categories[name],
            "上曲线": "是" if name in curves else "否",
            "区间起": str(m["start"]), "区间止": str(m["end"]),
            "年化": m["ann"], "波动": m["vol"], "夏普": m["sharpe"],
            "最大回撤": m["mdd"], "观测点数": m["n_days"],
            "每年观测": m["per_year"], "口径": notes[name],
        })
        print(f"  {name:<32} 年化 {m['ann']:>7.2%}  夏普 {m['sharpe']:>5.2f}  "
              f"回撤 {m['mdd']:>7.2%}  {m['start']}~{m['end']}")
    new_met = pl.DataFrame(new_met_rows)
    keep_m = old_met.filter(~pl.col("策略").is_in(list(curves.keys())))
    merged_m = pl.concat([keep_m, new_met], how="diagonal_relaxed")
    merged_m.write_parquet(met_path)
    print(f"\n✓ metrics 表: {old_met.height} → {merged_m.height} 行")

    # ── 落盘原始曲线 (便于复核) ──
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in curves.items():
        df.assign(策略=name).to_parquet(
            OUT_DIR / f"{name.replace('/', '_')}.parquet")
    print(f"✓ 原始曲线已存 {OUT_DIR}")

    print(f"\n当前 nav 表共 {merged.height} 行, "
          f"{merged['策略'].n_unique()} 条曲线")
    print("分类:", merged.group_by("分类").agg(
        pl.len().alias("n")).sort("n", descending=True).to_dicts())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

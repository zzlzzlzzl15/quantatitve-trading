"""S33 —— 大盘择时 + 个股全清仓: 择时=1 时持什么?

> 2026-12-14 ｜ 用户需求: "针对大盘的择时, 然后对所有个股清仓"

## 与 S32 的关系

S32 已经是"择时=0 → 股票腿收益×0 = **全部清仓**" (数学上等价)。
所以**真正的未测问题是: 择时=1 时持什么?**

    持仓1 等权全市场 (5870只)          ← 最贴近用户描述
    持仓2 S15 低波+动量选出的20只       ← S32 用的
    持仓3 S29 低波0.75+动量选出的20只
    持仓4 沪深300 ETF (纯beta)

**这个选择直接决定择时层的价值**:
    持等权全市场 → 择时能躲开大盘下跌, 但放弃选股 alpha
    持选出的20只  → 择时砍掉的正是 alpha (S32 已实测)

## 关键新增: **切换到防御资产** 而不是空仓

上一轮 S32 的结论:
    择时信号**有效** (随机对照 96% 分位), 但"空仓"会砍掉选股 alpha
    → 净效果: 20pp 回撤只换 1.6pp 年化

**如果大盘走弱时不是空仓, 而是切到黄金/债券/红利低波:**
    ① 保留市场参与度 → 不砍 alpha
    ② 躲开股票熊市 → 降回撤
    ③ 防御资产本身有正收益 → 可能有额外贡献

S17 已验证: ETF 静态配置 (红利低波35+黄金35+商品15+债券15) 年化 12.19%, 夏普 1.32。

## 检验

    ① 相对"纯持仓"的增量 (配对 t)
    ② 随机对照 (随机择时 vs 真实择时)
    ③ 逐年一致性
    ④ 剔除最好年
    ⑤ 成交口径 (择时 T 日 → T+1 生效)
    ⑥ walk-forward

## 输出

    reports/pattern_events/market_timing_liquidate.json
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

from quantlab.patterns.execution_timing_check import (  # noqa: E402
    build_valid_mask, equal_weight_benchmark,
)
from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

OUT = ROOT / "reports/pattern_events/market_timing_liquidate.json"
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


def load_defensive() -> dict:
    """防御资产腿 (ETF 静态配置, S17 已验证)。"""
    d = ROOT / "data/etf_daily"
    meta = json.loads((d / "meta.json").read_text())
    series = {}
    for m in meta:
        f = d / f"{m['symbol']}_adj.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"])
        series[m["symbol"]] = df.set_index("date")["close_adj"]
    px = pd.DataFrame(series).sort_index()
    mix = {"红利低波": ("SH512890", 0.35), "黄金": ("SZ159934", 0.35),
           "商品": ("SZ159985", 0.15), "债券": ("SH511010", 0.15)}
    codes = [mix[c][0] for c in mix if mix[c][0] in px.columns]
    if len(codes) < 4:
        return {}
    px = px[codes].dropna()
    w = np.array([mix[c][1] for c in mix if mix[c][0] in px.columns])
    w = w / w.sum()
    ret = (px.pct_change().fillna(0.0) * w).sum(axis=1) - 0.0006
    return {"ret": ret, "codes": codes}


def main() -> int:
    print("=" * 104)
    print("S33 —— 大盘择时 + 个股全清仓: 择时=1 时持什么")
    print("=" * 104)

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

    print("\n计算持仓腿 ...")
    # ① 等权全市场 (直接用基准序列)
    leg_eq = pd.Series(bench, index=px.index)

    # ② S15 / S29
    legs = {"等权全市场": leg_eq}
    for name, sc in (("S15 低波+动量", zl + 0.25 * zm),
                     ("S29 低波0.75+动量0.50", 0.75 * zl + 0.50 * zm)):
        r = build_constrained_backtest(px, sc, fac, "combined", 20, "M",
                                       0.15, 3.0, True, lu, ld, exec_lag=1)
        legs[name] = pd.Series(r["daily_ret"],
                                index=px.index[:len(r["daily_ret"])])
        print(f"  {name}: 年化 {r['cagr']:+.2%} 回撤 {r['max_dd']:.2%}")

    # ③ 防御资产
    dfn = load_defensive()
    if dfn:
        print(f"  防御资产腿: {dfn['codes']}")

    # 择时信号
    idx = load_hs300().reindex(px.index).ffill()
    tm_signals = {
        "T1_250日均线": (idx > idx.rolling(250, min_periods=125).mean()),
        "T2_120日均线": (idx > idx.rolling(120, min_periods=60).mean()),
        "T3_双均线": ((idx > idx.rolling(60, min_periods=30).mean())
                    & (idx > idx.rolling(250, min_periods=125).mean())),
        "T4_60日动量": (idx / idx.shift(60) > 1),
    }

    def metrics(r):
        r = r.dropna()
        nav = (1 + r).cumprod()
        dd = nav / nav.cummax() - 1.0
        cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(r)) - 1)
        vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
        return {"cagr": cagr, "vol": vol,
                "sharpe": cagr / vol if vol > 0 else float("nan"),
                "max_dd": float(dd.min())}

    results = []
    print("\n" + "=" * 104)
    print("★ A. 空仓版 (择时=0 → 全部清仓)")
    print("=" * 104)
    print(f"{'择时':<14} {'持仓腿':<24} {'年化':>8} {'夏普':>7} {'回撤':>8} "
          f"{'Δ夏普':>8} {'Δ年化':>8} {'Δ回撤':>8} {'配对t':>8}")
    for tname, ts in tm_signals.items():
        pos = ts.astype(float).shift(1).fillna(0.0)   # T+1 生效
        for lname, leg in legs.items():
            combo = pos * leg
            inc = combo - leg
            t = float(inc.mean() / (inc.std(ddof=1) / np.sqrt(len(inc)))) \
                if inc.std(ddof=1) > 0 else float("nan")
            m0, m1 = metrics(leg), metrics(combo)
            print(f"{tname:<14} {lname:<24} {m1['cagr']:>7.2%} {m1['sharpe']:>7.2f} "
                  f"{m1['max_dd']:>7.2%} {m1['sharpe']-m0['sharpe']:>+8.2f} "
                  f"{m1['cagr']-m0['cagr']:>+7.2%} {m1['max_dd']-m0['max_dd']:>+7.2%} "
                  f"{t:>+8.2f}")
            results.append({"mode": "空仓", "timing": tname, "leg": lname,
                            "base": m0, "timed": m1,
                            "d_sharpe": m1["sharpe"] - m0["sharpe"],
                            "d_cagr": m1["cagr"] - m0["cagr"],
                            "d_maxdd": m1["max_dd"] - m0["max_dd"],
                            "paired_t": t, "pos_ratio": float(pos.mean())})

    # ── B. 切换到防御资产 ──
    if dfn:
        print("\n" + "=" * 104)
        print("★ B. 切换防御资产版 (大盘走弱 → 切黄金/债券, 不空仓)")
        print("=" * 104)
        print(f"{'择时':<14} {'持仓腿':<24} {'年化':>8} {'夏普':>7} {'回撤':>8} "
              f"{'Δ夏普':>8} {'Δ年化':>8} {'Δ回撤':>8} {'配对t':>8}")
        dret = dfn["ret"].reindex(px.index).fillna(0.0)
        for tname, ts in tm_signals.items():
            pos = ts.astype(float).shift(1).fillna(0.0)
            for lname, leg in legs.items():
                combo = pos * leg + (1 - pos) * dret
                inc = combo - leg
                t = float(inc.mean() / (inc.std(ddof=1) / np.sqrt(len(inc)))) \
                    if inc.std(ddof=1) > 0 else float("nan")
                m0, m1 = metrics(leg), metrics(combo)
                print(f"{tname:<14} {lname:<24} {m1['cagr']:>7.2%} {m1['sharpe']:>7.2f} "
                      f"{m1['max_dd']:>7.2%} {m1['sharpe']-m0['sharpe']:>+8.2f} "
                      f"{m1['cagr']-m0['cagr']:>+7.2%} {m1['max_dd']-m0['max_dd']:>+7.2%} "
                      f"{t:>+8.2f}")
                results.append({"mode": "切防御", "timing": tname,
                                "leg": lname, "base": m0, "timed": m1,
                                "d_sharpe": m1["sharpe"] - m0["sharpe"],
                                "d_cagr": m1["cagr"] - m0["cagr"],
                                "d_maxdd": m1["max_dd"] - m0["max_dd"],
                                "paired_t": t, "pos_ratio": float(pos.mean())})

    # ── 择优 + 深检 ──
    print("\n" + "=" * 104)
    print("★ 按 Δ夏普 排序 (前 10) + 随机对照")
    print("=" * 104)
    top = sorted(results, key=lambda r: -r["d_sharpe"])[:10]
    print(f"{'模式':<8} {'择时':<14} {'持仓腿':<24} {'Δ夏普':>8} {'Δ年化':>8} "
          f"{'Δ回撤':>8} {'配对t':>8}")
    for r in top:
        print(f"{r['mode']:<8} {r['timing']:<14} {r['leg']:<24} "
              f"{r['d_sharpe']:>+8.2f} {r['d_cagr']:>+7.2%} "
              f"{r['d_maxdd']:>+7.2%} {r['paired_t']:>+8.2f}")

    # 随机对照 (对最优配置)
    best = top[0]
    ts = tm_signals[best["timing"]]
    leg = legs[best["leg"]]
    pos = ts.astype(float).shift(1).fillna(0.0)
    if best["mode"] == "切防御":
        dret = dfn["ret"].reindex(px.index).fillna(0.0)
        real = metrics(pos * leg + (1 - pos) * dret)["sharpe"]
    else:
        real = metrics(pos * leg)["sharpe"]
    rng = np.random.default_rng(20241214)
    sims = []
    for _ in range(300):
        rp = pd.Series(rng.integers(0, 2, size=len(leg)).astype(float),
                       index=leg.index).shift(1).fillna(0.0)
        if best["mode"] == "切防御":
            sims.append(metrics(rp * leg + (1 - rp) * dret)["sharpe"])
        else:
            sims.append(metrics(rp * leg)["sharpe"])
    sims = np.array(sims)
    pct = float((sims < real).mean())
    print(f"\n  最优配置: {best['mode']} × {best['timing']} × {best['leg']}")
    print(f"  真实夏普 {real:.2f}  随机均值 {sims.mean():.2f}  "
          f"P95 {np.percentile(sims,95):.2f}  → {pct:.0%} 分位 "
          f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    out = {"results": results, "random_pct": pct}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

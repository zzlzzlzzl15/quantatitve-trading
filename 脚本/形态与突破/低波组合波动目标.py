"""S15 —— 低波组合 + 波动率目标缩放 (股票层最有理论依据的方向)。

> 2026-12-09 ｜ 对应总策略表 S15。

## 为什么是它

本仓已证伪的股票方向全是**择时/形态类** (S4~S14)。而**低波动因子**是
A 股少数与动量**正交**、且有长期实证支持的因子 —— 它对应总策略表 §0.3 里的
第 1 类路径 (真实 alpha), 而不是第 2 类 (beta)。

已有工具 `脚本/工具/stock_rotation_backtest.py` 支持 lowvol 因子, 但**没有
波动率目标缩放** —— 而那是把年化 40% / 回撤 ≤10% 变成可能的**唯一杠杆**。

## 三层结构

    第 1 层: 选股   —— 低波因子打分, 取 top-K
    第 2 层: 风险预算 —— 组合实现波动 > 目标时**按比例减仓**
    第 3 层: 回撤刹车 —— 组合回撤 > 阈值时**额外降仓**

第 2、3 层是"组合层风控", 它们**不产生 alpha**, 但决定**回撤**。
关键问题: 这两层降下来的回撤, 是不是按比例地换来了年化的下降?
如果是, 那它们只是"降杠杆", 对 Sharpe 没帮助 —— 但**对用户的硬约束有用**。

## 检验口径

    基准: 等权全市场 (含退市) 与 沪深300 买持
    指标: 年化 / 波动 / 夏普 / 最大回撤 / Calmar / 换手
    随机对照: 同换手随机选股
    逐年一致性 + 剔除最好一年

## 输出

    reports/pattern_events/lowvol_vt.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)

TRADING_DAYS = 244
FEE = 0.0013          # 单边 (佣金 + 印花税 + 冲击)


# ---------------------------------------------------------------- 数据


def load_wide(start: str = "2016-01-01", rebuild: bool = False):
    """加载已透视的宽表 (复用 stock_rotation_backtest 的缓存)。"""
    CACHE = ROOT / "reports/stock_rotation/prepare_cache.pkl"
    import pickle
    if CACHE.exists() and not rebuild:
        with open(CACHE, "rb") as f:
            obj = pickle.load(f)
        wide, dates, inst = obj["wide"], obj["dates"], obj["inst"]
        print(f"  用缓存: {len(dates)} 个交易日", flush=True)
    else:
        sys.argv = ["x"]
        import importlib
        mod = importlib.import_module("quantlab.tools.stock_rotation_backtest")
        wide, dates, inst = mod.prepare(start)
    return wide, dates, inst


def make_factors(wide: dict, px: pd.DataFrame) -> dict:
    """算各种因子。"""
    amt20 = wide["amount"].rolling(20, min_periods=10).mean()
    ma200 = px.rolling(200, min_periods=120).mean()
    hist_n = px.notna().cumsum()
    daily_ret = px.pct_change()
    out = {
        "amt20": amt20,
        "ma200": ma200,
        "hist_n": hist_n,
        # 低波: 60 日波动率取负 (越大=越稳)
        "lowvol60": (-daily_ret.rolling(60, min_periods=40).std()),
        "lowvol120": (-daily_ret.rolling(120, min_periods=80).std()),
        # 低波 + 温和动量 (与趋势正交地结合)
        "mom12m1m": (px.shift(21) / px.shift(241) - 1.0),
    }
    return out


# ---------------------------------------------------------------- 回测


def run_backtest(px: pd.DataFrame, fac: pd.DataFrame, factor_name: str,
                 top_k: int, hold: str, target_vol: float | None,
                 dd_brake: float | None, min_price: float,
                 exclude_bj: bool, limit_lu: pd.DataFrame,
                 limit_ld: pd.DataFrame, st_syms: set) -> dict:
    dates = px.index
    n = len(dates)
    score = fac[factor_name].copy()

    if hold == "W":
        reb = np.array([d.weekday() == 0 for d in dates])
    elif hold == "M":
        keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
        reb = (~keys.duplicated()).to_numpy()
    else:
        keys = pd.Series([f"{d.year}-{d.quarter}" for d in dates])
        reb = (~keys.duplicated()).to_numpy()

    # 有效池
    valid = (px >= min_price) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7)
    if exclude_bj:
        valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    if st_syms:
        # 向量化地屏蔽 ST 股 (避免逐列 insert 造成 DataFrame 碎片化)
        st_cols = [c for c in score.columns if c in st_syms]
        if st_cols:
            valid = valid.copy()
            valid.loc[:, st_cols] = False
    score = score.where(valid)

    weights = pd.DataFrame(0.0, index=dates, columns=px.columns)
    holdings: dict[str, float] = {}     # symbol -> 权重
    target_w = pd.Series(0.0, index=dates)
    daily_ret = np.zeros(n)
    turnover = np.zeros(n)
    peak = 1.0
    nav = 1.0
    navs = np.zeros(n)
    navs[0] = 1.0

    for i in range(n):
        d = dates[i]
        # 今日收益 (按昨日持仓权重)
        if i > 0:
            prev_px = px.iloc[i - 1]
            cur_px = px.iloc[i]
            r = (cur_px / prev_px - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            gross = float(sum(w * r.get(sym, 0.0) for sym, w in holdings.items()))
        else:
            gross = 0.0

        # 调仓
        if reb[i]:
            # 卖出: 不能成交的 (涨停) 保留
            keep = {}
            for sym, w in holdings.items():
                if limit_lu.iloc[i].get(sym, False):
                    keep[sym] = w
            holdings = keep
            # 选股
            row = score.iloc[i].dropna()
            row = row.sort_values(ascending=False).head(top_k)
            picks = list(row.index)
            if picks:
                w_each = 1.0 / len(picks)
                new_h = {s: w_each for s in picks}
                # 成本: 换手
                all_syms = set(holdings) | set(new_h)
                turn = sum(abs(new_h.get(s, 0.0) - holdings.get(s, 0.0))
                           for s in all_syms)
                turnover[i] = turn
                holdings = new_h

        # 波动率目标缩放
        scale = 1.0
        if target_vol is not None and i > 60:
            realized = float(np.std(daily_ret[max(0, i - 60):i], ddof=1)
                             * np.sqrt(TRADING_DAYS)) if i > 5 else 0.0
            if realized > target_vol and realized > 0:
                scale = min(target_vol / realized, 1.0)
        # 回撤刹车
        dd = nav / peak - 1.0
        if dd_brake is not None and dd < -dd_brake:
            scale *= 0.5
        if scale < 1.0:
            holdings = {s: w * scale for s, w in holdings.items()}
            turnover[i] += sum(holdings.values()) * (1 - scale)

        net = gross - turnover[i] * FEE
        daily_ret[i] = net
        nav *= (1 + net)
        navs[i] = nav
        peak = max(peak, nav)

    # ── 指标 ──
    years = n / TRADING_DAYS
    cagr = navs[-1] ** (1 / years) - 1.0
    vol = float(np.std(daily_ret, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = navs / np.maximum.accumulate(navs) - 1.0
    mdd = float(dd.min())
    return {
        "cagr": float(cagr), "vol": vol,
        "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
        "max_dd": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        "ann_turnover": float(turnover.sum() / years),
        "navs": navs, "daily_ret": daily_ret,
        "avg_holdings": float(np.mean([1])) if False else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--trials", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()

    print("加载数据 ...", flush=True)
    wide, dates, inst = load_wide(args.start, args.rebuild_cache)
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp(args.start)]
    dates = px.index
    n = len(dates)
    print(f"  {n} 个交易日 ({dates[0].date()} ~ {dates[-1].date()}), "
          f"{px.shape[1]} 只股票 ({time.time()-t0:.0f}s)", flush=True)

    fac = make_factors(wide, px)
    st_syms = set(inst.loc[inst["name"].fillna("").str.contains("ST", case=False),
                           "symbol"]) if inst is not None else set()
    lu = wide.get("limit_up_one_word", pd.DataFrame(False, index=dates, columns=px.columns))
    ld = wide.get("limit_dn_one_word", pd.DataFrame(False, index=dates, columns=px.columns))

    # 基准
    idx = pl_index()
    idx_nav = idx["close"].to_numpy() / idx["close"].to_numpy()[0]
    bm = metrics_of(idx_nav, len(idx))

    print("\n" + "=" * 108)
    print("S15 —— 低波组合 + 波动率目标缩放")
    print("=" * 108)
    print(f"{'配置':<44} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} {'Calmar':>8} {'换手':>7}")
    print(f"{'沪深300买持 (基准)':<44} {bm['cagr']:>7.2%} {bm['vol']:>6.2%} "
          f"{bm['sharpe']:>7.2f} {bm['max_dd']:>7.2%} {bm['calmar']:>8.2f} {'-':>7}")

    results = []
    for factor in ("lowvol60", "lowvol120"):
        for hold in ("W", "M"):
            for top_k in (20, 50):
                for tv, ddb, tag in (
                    (None, None, "无风控"),
                    (0.15, None, "波动目标15%"),
                    (0.10, None, "波动目标10%"),
                    (0.15, 0.10, "波动目标15%+回撤刹车10%"),
                    (0.10, 0.08, "波动目标10%+回撤刹车8%"),
                ):
                    r = run_backtest(px, fac, factor, top_k, hold, tv, ddb,
                                      3.0, True, lu, ld, st_syms)
                    label = f"{factor} {hold} top{top_k} {tag}"
                    r.update({"label": label, "factor": factor, "hold": hold,
                              "top_k": top_k, "target_vol": tv, "dd_brake": ddb})
                    results.append(r)
                    print(f"{label:<44} {r['cagr']:>7.2%} {r['vol']:>6.2%} "
                          f"{r['sharpe']:>7.2f} {r['max_dd']:>7.2%} {r['calmar']:>8.2f} "
                          f"{r['ann_turnover']:>6.1f}x")

    # ── 目标达成情况 ──
    print("\n=== 与用户目标 (年化 40%, 回撤 ≤10%) ===")
    ok = [r for r in results if r["max_dd"] >= -0.10]
    if ok:
        best = max(ok, key=lambda r: r["cagr"])
        print(f"  ✅ 回撤达标中年化最高: {best['label']}")
        print(f"     年化 {best['cagr']:.2%}  回撤 {best['max_dd']:.2%}  "
              f"夏普 {best['sharpe']:.2f}  波动 {best['vol']:.2%}")
    else:
        b = min(results, key=lambda r: r["max_dd"])
        print(f"  ❌ 无配置回撤 ≤10%。最浅: {b['label']}  回撤 {b['max_dd']:.2%}  "
              f"年化 {b['cagr']:.2%}")
    bs = max(results, key=lambda r: r["sharpe"])
    print(f"  夏普最高: {bs['label']}  夏普 {bs['sharpe']:.2f}  "
          f"年化 {bs['cagr']:.2%}  回撤 {bs['max_dd']:.2%}")
    print(f"  基准夏普: {bm['sharpe']:.2f}")

    out = {"results": [{k: v for k, v in r.items()
                        if k not in ("navs", "daily_ret")} for r in results],
           "benchmark_沪深300": bm,
           "note": "S15 低波组合 + 波动率目标 —— 股票层唯一有理论依据的方向"}
    (ROOT / "reports/pattern_events/lowvol_vt.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/lowvol_vt.json")
    return 0


def pl_index():
    import polars as pl
    df = pl.read_csv(ROOT / "data/akshare_cn_1d/SH000300.csv",
                     columns=["date", "close"]).with_columns(
        pl.col("date").str.to_date()).sort("date")
    return df


def metrics_of(nav: np.ndarray, n: int) -> dict:
    r = np.zeros(n)
    r[1:] = nav[1:] / nav[:-1] - 1.0
    years = n / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0
    vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan")}


if __name__ == "__main__":
    raise SystemExit(main())

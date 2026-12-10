#!/usr/bin/env python3
"""用**正确基准**重算 qlib 的超额 —— 复查 BACKTEST_AUDIT 的 "+17.76% 真 alpha"。

## 为什么要重算

`BACKTEST_AUDIT.md` 的结论: qlib Alpha158 的"真实 alpha 年化超额 +17.76%"
(从 +33.21% 打折而来)。

但那个超额是相对 **qlib 的 bench 列**算的, 而 qlib 的 bench 是沪深300,
且其 `csi300` 成分表**只有今天的快照** → **幸存者偏差**。

本仓已测出:
    沪深300 (市值加权)      2020-2026 年化 -0.63%
    等权全市场 (含退市)     2020-2026 年化 +8.44%
    qlib 成分等权 (幸存者)   2020-2026 年化 +15.09%
    → 幸存者偏差贡献 **+6.66%/年**

**所以: 用等权全市场 (含退市) 当基准重算, 才是正确的超额口径。**

## 本脚本

用 S19 跑出的 qlib 组合逐日收益 (从 mlflow artifact 读),
分别对三个基准算超额:
    1. qlib 自己的 bench (市值加权沪深300) —— 旧口径
    2. 本仓的 SH000300.csv                —— 同上, 但验证一致性
    3. **等权全市场 (含退市)**            —— 正确口径

并做:
    - beta 分解 (对每个基准)
    - 逐年超额
    - 剔除最好一年
    - 成本敏感性

## 输出

    reports/pattern_events/qlib_alpha_recheck.json
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244
FEE = 0.0013


def equal_weight_market(start: str) -> pd.Series:
    """等权全市场 (含退市) 的日收益。"""
    import polars as pl
    rows = []
    prev: dict = {}
    out_dates = []
    out_rets = []
    for p in sorted(glob.glob(str(ROOT / "external/tick-stock-panel/data/"
                                    "kline_daily_enriched/date=*/part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < start:
            continue
        part = pl.read_parquet(p, columns=["symbol", "date", "close"])
        if not part.height:
            continue
        part = part.with_columns(pl.col("date").cast(pl.Utf8).str.to_date(),
                               pl.col("close").cast(pl.Utf8, strict=False)
                               .str.replace("--", None)
                               .cast(pl.Float64, strict=False))
        cur = {s: c for s, c in zip(part["symbol"].to_list(),
                                     part["close"].to_list())
               if c is not None and c > 0}
        d = part["date"][0]
        if prev:
            tot, cnt = 0.0, 0
            for s, p1 in cur.items():
                p0 = prev.get(s)
                if p0 and p1 and p0 > 0:
                    tot += p1 / p0 - 1.0
                    cnt += 1
            out_rets.append(tot / cnt if cnt else 0.0)
        else:
            out_rets.append(0.0)
        out_dates.append(d)
        prev = cur
    return pd.Series(out_rets, index=pd.DatetimeIndex(out_dates))


def analyze(daily: np.ndarray, bench: np.ndarray, label: str) -> dict:
    ex = daily - bench
    nav = np.cumprod(1 + ex)
    years = len(ex) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0
    vol = float(np.std(ex, ddof=1) * np.sqrt(TRADING_DAYS))
    var_b = float(np.var(bench, ddof=1))
    beta = float(np.cov(ex, bench, ddof=1)[0, 1] / var_b) if var_b > 0 else 0.0
    alpha = float(np.mean(ex) - beta * np.mean(bench)) * TRADING_DAYS
    t = float(np.mean(ex) / (np.std(ex, ddof=1) / len(ex) ** 0.5)) if ex.std() > 0 else float("nan")
    return {"label": label, "excess_cagr": cagr, "excess_vol": vol,
            "excess_sharpe": cagr / vol if vol > 0 else float("nan"),
            "beta": beta, "alpha_annual": alpha, "t_daily": t,
            "daily_excess": ex}


def main() -> int:
    pats = sorted(glob.glob(str(ROOT / "mlruns" / "**" / "report_normal_1day.pkl"),
                            recursive=True), key=lambda p: os.path.getmtime(p))
    # 取"真实"那个 (不是随机的): 找有 200 只持仓的
    target = None
    for p in reversed(pats):
        base = os.path.dirname(p)
        pos_pkl = os.path.join(base, "positions_normal_1day.pkl")
        if not os.path.exists(pos_pkl):
            continue
        pos = pickle.load(open(pos_pkl, "rb"))
        ks = list(pos.keys())
        if not ks:
            continue
        cnt = len(pos[ks[len(ks) // 2]].get_stock_list())
        if cnt >= 150:
            target = p
            break
    if target is None:
        print("找不到真实组的 artifact")
        return 1
    print(f"数据源: {target}")

    rep = pickle.load(open(target, "rb"))
    daily = rep["return"].to_numpy().astype(float)
    turn = rep["turnover"].to_numpy().astype(float)
    dates = rep.index
    qlib_bench = rep["bench"].to_numpy().astype(float)
    n = len(dates)

    # 本仓沪深300
    idx = pd.read_csv(ROOT / "data/akshare_cn_1d/SH000300.csv",
                      usecols=["date", "close"])
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.set_index("date")["close"].reindex(dates).ffill()
    my_bench = idx.pct_change().fillna(0.0).to_numpy()

    # 等权全市场 (含退市)
    print("计算等权全市场基准 (含退市) ...", flush=True)
    ew = equal_weight_market(str(dates[0].date()))
    ew = ew.reindex(dates).fillna(0.0).to_numpy()

    print("\n" + "=" * 92)
    print("qlib Alpha158 超额 —— 三种基准口径对比")
    print("=" * 92)
    print(f"区间 {dates[0].date()} ~ {dates[-1].date()}, {n} 个交易日\n")
    for nm, b, note in (("qlib自带bench", qlib_bench, "市值加权沪深300 (旧口径)"),
                        ("本仓沪深300", my_bench, "市值加权 (与 qlib 一致)"),
                        ("等权全市场(含退市)", ew, "**正确口径**")):
        bm_cagr = np.prod(1 + b) ** (TRADING_DAYS / n) - 1
        r = analyze(daily, b, nm)
        print(f"  {nm} ({note})")
        print(f"    基准年化 {bm_cagr:+.2%}   组合年化 "
              f"{np.prod(1+daily)**(TRADING_DAYS/n)-1:+.2%}")
        print(f"    超额年化 {r['excess_cagr']:+.2%}  超额波动 {r['excess_vol']:.2%}  "
              f"超额夏普 {r['excess_sharpe']:.2f}")
        print(f"    beta {r['beta']:+.3f}  **alpha {r['alpha_annual']:+.2%}/年**  "
              f"t {r['t_daily']:+.2f}")
        print()

    # 逐年 + 剔除最好年 (用正确基准)
    r = analyze(daily, ew, "等权全市场")
    ex = r["daily_excess"]
    yrs = dates.year.to_numpy()
    byy = {int(y): float(np.prod(1 + ex[yrs == y]) - 1) for y in np.unique(yrs)}
    print("=== 逐年超额 (对等权全市场) ===")
    for y, v in sorted(byy.items()):
        print(f"  {y}: {v:+7.2%}")
    pos = sum(1 for v in byy.values() if v > 0)
    best = max(byy, key=lambda k: byy[k])
    rest = [v for k, v in byy.items() if k != best]
    print(f"\n  逐年为正 {pos}/{len(byy)}")
    print(f"  剔除最好年 ({best}: {byy[best]:+.2%}) → 均值 {np.mean(rest):+.2%} "
          f"(原 {np.mean(list(byy.values())):+.2%})")

    # 成本敏感性 (对正确基准)
    print("\n=== 成本敏感性 (对等权全市场基准) ===")
    print(f"  {'单边成本':>10} {'超额年化':>10} {'超额夏普':>10}")
    for fee in (0.0005, 0.0013, 0.0020, 0.0030):
        net = daily - turn * fee
        rr = analyze(net, ew, "")
        print(f"  {fee:>9.2%} {rr['excess_cagr']:>9.2%} {rr['excess_sharpe']:>10.2f}")

    def clean(d: dict) -> dict:
        return {k: (float(v) if isinstance(v, (np.floating, np.integer))
                    else v) for k, v in d.items() if k != "daily_excess"}

    out = {
        "period": f"{dates[0].date()} ~ {dates[-1].date()}",
        "qlib_bench": clean(analyze(daily, qlib_bench, "qlib自带bench")),
        "my_bench": clean(analyze(daily, my_bench, "本仓沪深300")),
        "equal_weight_full_market": clean(analyze(daily, ew, "等权全市场")),
        "by_year": byy, "years_positive": f"{pos}/{len(byy)}",
        "remove_best_year": {"best": best, "keep_mean": float(np.mean(rest)),
                             "orig_mean": float(np.mean(list(byy.values())))},
        "note": "对照 BACKTEST_AUDIT 的 +17.76% —— 那是相对市值加权指数(且有幸存者偏差)算的",
    }
    (ROOT / "reports/pattern_events/qlib_alpha_recheck.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print("\n已保存 reports/pattern_events/qlib_alpha_recheck.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

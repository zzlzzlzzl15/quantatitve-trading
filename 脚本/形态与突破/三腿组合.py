"""三腿组合 —— 股票 (低波+动量) + 期货 (趋势) + ETF 多资产。

> 2026-12-09 ｜ 对应总策略表 S16 的扩展。

## 为什么做这个

当前最好的两条腿:
    股票腿 (S15): 低波+0.25动量+波动目标15%
        年化 +6.60%  波动 11.11%  夏普 0.59  回撤 -31.26%  beta 0.19
    期货腿 (S1.2): 趋势+基差+小盘筛选+放量降权
        年化 +28.80%  波动 9.00%  夏普 3.20  回撤 -8.00%  beta ≈0
    两腿相关 +0.014 → 组合夏普 3.20

S17 发现的第三条腿:
    ETF 多资产 (红利低波+黄金+商品+债券 35/35/15/15)
        年化 +12.19%  波动 9.21%  夏普 1.32  回撤 -14.02%

**目标 (年化 40% / 回撤 ≤10%) 需要夏普 ≈ 4。**
三腿如果彼此低相关, 夏普可能进一步提升 —— 这是目前最接近 4 的路径。

## 关键问题

ETF 腿只有 2019 年后有完整数据 (多数 ETF 2020 年才成立), 所以三腿回测
只能从 2019 起。这比 S16 的 2016 起点短 —— **必须在文档里说清楚**。

## 输出

    reports/pattern_events/three_leg.json
"""
from __future__ import annotations

import argparse
import json
import sys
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


def load_etf_leg(start: str) -> pd.Series:
    """ETF 多资产腿 (静态权重 35/35/15/15)。"""
    d = ROOT / "data" / "etf_daily"
    mix = {"红利低波": 0.35, "黄金": 0.35, "商品": 0.15, "债券": 0.15}
    code_of = {"红利低波": "SH512890", "黄金": "SZ159934",
               "商品": "SZ159985", "债券": "SH511010"}
    daily = None
    for cat, wt in mix.items():
        f = d / f"{code_of[cat]}_adj.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"])
        s = df.set_index("date")["close_adj"].pct_change().fillna(0.0)
        daily = (s * wt) if daily is None else (daily + s * wt)
    return daily.loc[daily.index >= pd.Timestamp(start)]


def metrics(daily: np.ndarray, label: str) -> dict:
    nav = np.cumprod(1 + daily)
    years = len(daily) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0 if nav[-1] > 0 else -1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"label": label, "cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
            "nav": nav}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    args = ap.parse_args()

    import importlib
    mod = importlib.import_module("quantlab.patterns.股期对冲组合")

    print("计算股票腿 ...", flush=True)
    stock = mod.stock_leg(args.start)
    print("计算期货腿 ...", flush=True)
    fut = mod.futures_leg(args.start)
    print("计算 ETF 腿 ...", flush=True)
    etf = load_etf_leg(args.start)

    idx = stock.index.intersection(fut.index).intersection(etf.index).sort_values()
    s = stock.reindex(idx).fillna(0.0).to_numpy()
    f = fut.reindex(idx).fillna(0.0).to_numpy()
    e = etf.reindex(idx).fillna(0.0).to_numpy()
    n = len(idx)
    print(f"对齐后 {n} 个交易日 ({idx[0].date()} ~ {idx[-1].date()})")

    print("\n" + "=" * 100)
    print("三腿组合 —— 股票 / 期货 / ETF多资产")
    print("=" * 100)
    corr = np.corrcoef(np.vstack([s, f, e]))
    print("相关性矩阵:")
    names = ["股票", "期货", "ETF "]
    for i, nm in enumerate(names):
        print(f"  {nm:<6} " + " ".join(f"{corr[i, j]:+.3f}" for j in range(3)))

    print(f"\n{'配置':<38} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} "
          f"{'Calmar':>8} {'年化/回撤':>9}")
    results = []
    # 单腿
    for nm, arr, wt in (("股票腿", s, {"stock": 1.0, "futures": 0.0, "etf": 0.0}),
                        ("期货腿", f, {"stock": 0.0, "futures": 1.0, "etf": 0.0}),
                        ("ETF腿", e, {"stock": 0.0, "futures": 0.0, "etf": 1.0})):
        m = metrics(arr, nm)
        m["weights"] = wt
        results.append(m)
        print(f"{nm:<38} {m['cagr']:>7.2%} {m['vol']:>6.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m['calmar']:>8.2f}")

    # 两腿 (S16)
    for ws in (0.0, 0.2, 0.3):
        combo = ws * s + (1 - ws) * f
        m = metrics(combo, f"股票{ws:.0%}+期货{1-ws:.0%}")
        m["weights"] = {"stock": ws, "futures": 1 - ws, "etf": 0.0}
        results.append(m)
        rpd = m["cagr"] / abs(m["max_dd"]) if m["max_dd"] < 0 else float("nan")
        print(f"{m['label']:<38} {m['cagr']:>7.2%} {m['vol']:>6.2%} "
              f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%} {m['calmar']:>8.2f} {rpd:>9.2f}")

    # 三腿
    for ws in (0.1, 0.2, 0.3):
        for we in (0.0, 0.2, 0.3, 0.4):
            wf = 1 - ws - we
            if wf <= 0.05:
                continue
            combo = ws * s + wf * f + we * e
            m = metrics(combo, f"股票{ws:.0%}+期货{wf:.0%}+ETF{we:.0%}")
            m["weights"] = {"stock": ws, "futures": wf, "etf": we}
            results.append(m)
            rpd = m["cagr"] / abs(m["max_dd"]) if m["max_dd"] < 0 else float("nan")
            print(f"{m['label']:<38} {m['cagr']:>7.2%} {m['vol']:>6.2%} "
                  f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%} {m['calmar']:>8.2f} "
                  f"{rpd:>9.2f}")

    # 逐年
    print("\n=== 逐年 (夏普前 5) ===")
    top5 = sorted(results, key=lambda r: -r["sharpe"])[:5]
    yrs = np.array([d.year for d in idx])
    for r in top5:
        combo = (r["weights"]["stock"] * s + r["weights"]["futures"] * f +
                 r["weights"]["etf"] * e)
        byy = {int(y): float(np.prod(1 + combo[yrs == y]) - 1) for y in np.unique(yrs)}
        chk = check_remove_best_year(byy, label=r["label"])
        r["by_year"] = byy
        r["remove_best_year"] = {"通过": chk["通过"], "说明": chk["说明"]}
        pos = sum(1 for v in byy.values() if v > 0)
        print(f"\n  {r['label']}  (逐年 {pos}/{len(byy)}, "
              f"{'✅' if chk['通过'] else '❌'} {chk['说明']})")
        print("    " + " ".join(f"{y}:{v:+.1%}" for y, v in sorted(byy.items())))

    # 目标
    print("\n=== 与用户目标 (年化 40%, 回撤 ≤10%) ===")
    strat = [r for r in results if "weights" in r]
    ok = [r for r in strat if r["max_dd"] >= -0.10]
    if ok:
        b = max(ok, key=lambda r: r["cagr"])
        print(f"  ✅ 回撤达标中年化最高: {b['label']}")
        print(f"     年化 {b['cagr']:.2%}  回撤 {b['max_dd']:.2%}  夏普 {b['sharpe']:.2f}")
    else:
        b = min(strat, key=lambda r: r["max_dd"])
        print(f"  ❌ 无配置回撤 ≤10%。最浅: {b['label']}  回撤 {b['max_dd']:.2%}  "
              f"年化 {b['cagr']:.2%}")
    bs = max(strat, key=lambda r: r["sharpe"])
    rpd = bs["cagr"] / abs(bs["max_dd"]) if bs["max_dd"] < 0 else float("nan")
    print(f"  夏普最高: {bs['label']}  夏普 {bs['sharpe']:.2f}  年化 {bs['cagr']:.2%}  "
          f"回撤 {bs['max_dd']:.2%}  年化/回撤 {rpd:.2f}")

    out = {"correlation": corr.tolist(), "names": names,
           "results": [{k: v for k, v in r.items() if k != "nav"} for r in results],
           "period": f"{idx[0].date()} ~ {idx[-1].date()}",
           "n_days": int(n)}
    (ROOT / "reports/pattern_events/three_leg.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/three_leg.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

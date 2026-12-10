"""S19 对照检验 —— 因子 alpha 是**真实选股能力**还是 beta?

## 问题

S19 初测 (qlib LightGBM+Alpha158, top100 n_drop10):
    年化超额 22.90%  回撤 -6.70%  IR 2.72  IC 0.0318

看起来很好。但 qlib 的 "excess return" 是**相对基准的超额**, 已经扣掉了 beta。
那它是真的 alpha 吗? 需要:
  1. **逐年一致性**
  2. **剔除最好一年** (时段依赖)
  3. **beta 分解**: alpha = mean(超额) - beta × mean(基准)
  4. **换手与成本**: 从逐日序列里读真实换手, 算成本敏感性
  5. **随机对照**: 把打分换成随机数, 走完全相同的流程

## 数据来源

mlflow artifact: `mlruns/**/report_normal_1day.pkl`
    列: account / return / total_turnover / turnover / total_cost / cost / value / cash / bench
    → `return` = 组合日收益, `bench` = 基准日收益
    → `turnover` = 当日换手率, `cost` = 当日成本

## 输出

    reports/pattern_events/factor_control.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244


def latest_report(after: float | None = None) -> pd.DataFrame | None:
    """取最新的 report_normal_1day.pkl (可选: 只看某时刻之后的)。"""
    pats = glob.glob(str(ROOT / "mlruns" / "**" / "report_normal_1day.pkl"),
                     recursive=True)
    if not pats:
        return None
    if after is not None:
        pats = [p for p in pats if os.path.getmtime(p) >= after]
    if not pats:
        return None
    newest = max(pats, key=lambda p: os.path.getmtime(p))
    with open(newest, "rb") as f:
        df = pickle.load(f)
    df["_file"] = newest
    return df


def metrics(daily: np.ndarray, label: str) -> dict:
    nav = np.cumprod(1 + daily)
    years = len(daily) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"label": label, "cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="lightgbm_Alpha158_k100_d10")
    args = ap.parse_args()

    log = (ROOT / "reports/pattern_events/s19_runs" / f"{args.tag}.log")
    df = latest_report()
    if df is None:
        print("找不到 report_normal_1day.pkl")
        return 1
    print(f"数据源: {df['_file'].iloc[0]}")
    print(f"  {df.shape[0]} 个交易日, {df.index[0].date()} ~ {df.index[-1].date()}")

    ret = df["return"].to_numpy().astype(float)
    bench = df["bench"].to_numpy().astype(float)
    turn = df["turnover"].to_numpy().astype(float) if "turnover" in df else None
    cost = df["cost"].to_numpy().astype(float) if "cost" in df else None

    m = metrics(ret, "组合总收益")
    m_ex = metrics(ret - bench, "超额")
    print("\n" + "=" * 88)
    print(f"S19 对照 —— {args.tag}")
    print("=" * 88)
    print(f"  组合总收益: 年化 {m['cagr']:+.2%}  波动 {m['vol']:.2%}  "
          f"夏普 {m['sharpe']:.2f}  回撤 {m['max_dd']:.2%}")
    print(f"  超额(相对基准): 年化 {m_ex['cagr']:+.2%}  波动 {m_ex['vol']:.2%}  "
          f"夏普 {m_ex['sharpe']:.2f}  回撤 {m_ex['max_dd']:.2%}")

    # ── 换手与成本 ──
    print("\n=== 换手与成本 ===")
    if turn is not None:
        ann_turn = float(np.mean(turn) * TRADING_DAYS)
        print(f"  年换手 {ann_turn:.1f} 倍")
        if cost is not None:
            ann_cost = float(np.mean(cost) * TRADING_DAYS)
            print(f"  年成本占净值 {ann_cost:.2%}")
            print(f"  → 成本占年化的 {ann_cost/max(m['cagr'],1e-9):.0%}")
    # 成本敏感性: 把成本按不同单边费率重算
    print(f"\n  {'单边成本':>10} {'年化':>9} {'夏普':>7} {'回撤':>9}")
    for fee in (0.0005, 0.0013, 0.0020, 0.0030):
        if turn is None:
            break
        net = ret - turn * fee
        mm = metrics(net, "")
        print(f"  {fee:>9.2%} {mm['cagr']:>8.2%} {mm['sharpe']:>7.2f} "
              f"{mm['max_dd']:>8.2%}")

    # ── 逐年 ──
    yrs = df.index.year.to_numpy()
    byy = {}
    for y in np.unique(yrs):
        mk = yrs == y
        byy[int(y)] = float(np.prod(1 + (ret - bench)[mk]) - 1)
    print("\n=== 逐年超额 ===")
    for y, v in sorted(byy.items()):
        print(f"  {y}: {v:+7.2%}")
    pos = sum(1 for v in byy.values() if v > 0)
    best = max(byy, key=lambda k: byy[k])
    rest = [v for k, v in byy.items() if k != best]
    keep = float(np.mean(rest))
    orig = float(np.mean(list(byy.values())))
    print(f"\n  逐年为正 {pos}/{len(byy)}")
    print(f"  剔除最好年 ({best}: {byy[best]:+.2%}) → 均值 {keep:+.2%} "
          f"(原 {orig:+.2%}, 保留 {keep/orig:.0%})")

    # ── beta 分解 ──
    ex = ret - bench
    var_b = float(np.var(bench, ddof=1))
    beta = float(np.cov(ex, bench, ddof=1)[0, 1] / var_b) if var_b > 0 else 0.0
    alpha = float(np.mean(ex) - beta * np.mean(bench)) * TRADING_DAYS
    print(f"\n=== beta 分解 (超额腿 vs 基准) ===")
    print(f"  beta {beta:+.3f}   alpha {alpha:+.2%}/年")
    print(f"  → alpha 接近 0 = 超额只是 beta 的残留")

    # ── 对冲后 ──
    print("\n=== 指数对冲后 (用 beta × 基准 对冲掉 beta) ===")
    print(f"  {'对冲比例':>10} {'年化':>9} {'波动':>7} {'夏普':>7} {'回撤':>9}")
    for hedge in (0.0, 0.5, 0.8, 0.9, 1.0):
        h = ex - hedge * beta * bench
        mm = metrics(h, "")
        print(f"  {hedge:>9.0%} {mm['cagr']:>8.2%} {mm['vol']:>6.2%} "
              f"{mm['sharpe']:>7.2f} {mm['max_dd']:>8.2%}")

    out = {
        "tag": args.tag,
        "source": df["_file"].iloc[0],
        "period": f"{df.index[0].date()} ~ {df.index[-1].date()}",
        "组合总收益": m, "超额": m_ex,
        "ann_turnover": (float(np.mean(turn) * TRADING_DAYS)
                         if turn is not None else None),
        "by_year": byy, "years_positive": f"{pos}/{len(byy)}",
        "remove_best_year": {"best": best, "keep_mean": keep, "orig_mean": orig},
        "beta_decomposition": {"beta": beta, "alpha_annual": alpha},
    }
    (ROOT / "reports/pattern_events/factor_control.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/factor_control.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

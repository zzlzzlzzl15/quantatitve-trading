"""形态策略的稳健性扫描 —— 参数敏感度 + 随机对照。

## 为什么必须做这个

形态策略的回测结果对止损/止盈参数**极度敏感**:
    -8% 止损 → -29%   |   -3% 止损 → +441%   |   无止损 → -58%

这种敏感度是**过拟合的典型特征** —— 如果形态真的携带信息,
小幅改动止盈止损不应该让结果从大幅亏损变成大幅盈利。

本脚本做两件事:

1. **参数网格扫描** (walk-forward 分段): 每个参数组合在**训练段**上算,
   然后用测试段的实际收益评估。这样"选参数"这件事本身也被 out-of-sample 检验。
2. **随机对照**: 同样信号日、同样持仓数、随机选股, 跑 N 个种子,
   看真实策略的收益在随机分布里的分位数。

## 判定标准 (事先声明, 防止事后挑标准)

一个形态策略被认为"有信息", 必须同时满足:
  A. 超额收益 t 统计 ≥ 2 (Bonferroni 后 ≥ 2.97 for 183 组合)
  B. 逐年超额为正 ≥ 70%
  C. 收益分位 ≥ 95% (显著优于随机对照组)
  D. walk-forward 后仍为正 (不能是全样本最优)

任何一条不满足 → 结论是"没有找到可用的信息", 而不是"换个参数再试试"。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.backtest_talib_stocks import (  # noqa: E402
    TEMPLATE_PARAMS, align_benchmark, backtest, build_signal_index,
    load_bars, load_benchmark, stats_from_nav, yearly_table,
)

SIGNALS = ROOT / "reports" / "pattern_events" / "stock_talib_signals.parquet"


def run(bars, sig, template, params, cash, fill, start, end, seed,
        exit_sig=None, regime_map=None, use_regime=False):
    trades, _, nav = backtest(
        bars, sig, template, params, cash0=cash, fill=fill,
        start=start, end=end, seed=seed, exit_sig=exit_sig,
        regime_map=regime_map, use_regime=use_regime)
    bench = load_benchmark(start, end)
    ex = align_benchmark(nav, bench) if not bench.is_empty() else pl.DataFrame()
    st = stats_from_nav(nav, cash, ex)
    yt = yearly_table(nav, cash)
    return st, nav, yt, trades


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="entry-signal")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--cash", type=float, default=100_000.0)
    ap.add_argument("--fill", choices=["open", "close"], default="open")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--signals", default=None)
    ap.add_argument("--wf", action="store_true",
                    help="walk-forward: 训练段选参数, 测试段评估")
    ap.add_argument("--wf-train-years", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else None

    sig_all = pl.read_parquet(
        Path(args.signals) if args.signals else SIGNALS
    ).with_columns(pl.col("date").cast(pl.Date))
    params0 = TEMPLATE_PARAMS[args.template]
    sig = build_signal_index(sig_all, args.template, params0)
    exit_sig = sig_all if args.template == "entry-exit" else None
    syms = sorted(set(sig["symbol"].to_list())) if not sig.is_empty() else []
    bars = load_bars(start, end, syms if syms else None)
    bench = load_benchmark(start, end)
    print(f"模板 {args.template} | 日K {bars.height} 行 | {time.time()-t0:.0f}s",
          flush=True)

    # ── 参数网格 ──
    grid = []
    for sl in [None, -0.03, -0.05, -0.08, -0.12]:
        for tp in [None, 0.10, 0.15, 0.25]:
            for hd in [5, 10, 20]:
                grid.append({"stop_loss": sl, "take_profit": tp, "hold_days": hd})
    print(f"参数网格 {len(grid)} 组", flush=True)

    rows = []
    for i, g in enumerate(grid):
        p = dict(params0)
        p.update(g)
        st, nav, yt, trades = run(bars, sig, args.template, p, args.cash,
                                   args.fill, start, end, 20240101,
                                   exit_sig=exit_sig)
        rows.append({
            "stop_loss": g["stop_loss"], "take_profit": g["take_profit"],
            "hold_days": g["hold_days"],
            "总收益": st.get("总收益", 0.0), "年化": st.get("年化", 0.0),
            "超额": st.get("超额", 0.0), "超额t": st.get("超额t", 0.0),
            "最大回撤": st.get("最大回撤", 0.0), "夏普": st.get("夏普", 0.0),
            "逐年为正": int((yt["收益"] > 0).sum()) if yt.height else 0,
            "交易数": len(trades),
        })
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(grid)}, {time.time()-t0:.0f}s", flush=True)
    res = pl.DataFrame(rows)
    print("\n=== 参数网格 (按总收益排序, 前 10) ===")
    print(res.sort("总收益", descending=True).head(10))
    print("\n=== 参数网格 (按超额排序, 前 10) ===")
    print(res.sort("超额", descending=True).head(10))

    best = res.sort("总收益", descending=True).head(1).to_dicts()[0]
    print(f"\n全样本最优: 止损={best['stop_loss']} 止盈={best['take_profit']} "
          f"持有={best['hold_days']}天 → 收益 {best['总收益']:+.2%} "
          f"超额 {best['超额']:+.2%}")

    # ── walk-forward: 训练段选参数 → 测试段评估 ──
    wf_rows = []
    if args.wf:
        print("\n=== walk-forward ===", flush=True)
        # 按年切段: 每 N 年训练, 后面 1 年测试
        years = sorted(set(range(start.year, (end or date.today()).year + 1)))
        for k in range(0, len(years) - args.wf_train_years, args.wf_train_years):
            tr_years = years[k:k + args.wf_train_years]
            te_year = years[k + args.wf_train_years]
            tr_start = date(tr_years[0], 1, 1)
            tr_end = date(tr_years[-1], 12, 31)
            te_start = date(te_year, 1, 1)
            te_end = date(te_year, 12, 31)
            # 训练段选参数
            best_p, best_score = None, -1e18
            for g in grid:
                p = dict(params0)
                p.update(g)
                st, _, _, _ = run(bars, sig, args.template, p, args.cash,
                                  args.fill, tr_start, tr_end, 20240101,
                                  exit_sig=exit_sig)
                score = st.get("总收益", -9e9)
                if score > best_score:
                    best_score, best_p = score, g
            # 测试段评估
            p = dict(params0)
            p.update(best_p)
            st, _, yt, _ = run(bars, sig, args.template, p, args.cash,
                               args.fill, te_start, te_end, 20240101,
                               exit_sig=exit_sig)
            wf_rows.append({
                "训练段": f"{tr_years[0]}-{tr_years[-1]}", "测试年": te_year,
                "选中止损": best_p["stop_loss"], "选中止盈": best_p["take_profit"],
                "选中持有": best_p["hold_days"],
                "训练收益": best_score, "测试收益": st.get("总收益", 0.0),
                "测试超额": st.get("超额", 0.0), "测试t": st.get("超额t", 0.0),
            })
            print(f"  {wf_rows[-1]['训练段']} → {te_year}: "
                  f"止损={best_p['stop_loss']} 止盈={best_p['take_profit']} "
                  f"持有={best_p['hold_days']} | 测试收益 "
                  f"{wf_rows[-1]['测试收益']:+.2%}", flush=True)
        wf = pl.DataFrame(wf_rows)
        print("\n=== walk-forward 结果 ===")
        print(wf)
        print(f"\nwalk-forward 测试段为正: "
              f"{int((wf['测试收益'] > 0).sum())}/{wf.height}")

    # ── 随机对照 (用最优参数 + 基准参数各跑一组) ──
    rnd_rows = []
    for label, g in [("基准参数", {"stop_loss": -0.08, "take_profit": 0.15,
                                   "hold_days": 10}),
                     ("全样本最优", {k: best[k] for k in
                                     ("stop_loss", "take_profit", "hold_days")})]:
        p = dict(params0)
        p.update(g)
        rets = []
        for s in range(args.n_seeds):
            st, _, _, _ = run(bars, sig, "random", p, args.cash, args.fill,
                               start, end, 1000 + s * 7919)
            rets.append(st.get("总收益", 0.0))
        real_st, _, _, _ = run(bars, sig, args.template, p, args.cash,
                               args.fill, start, end, 20240101,
                               exit_sig=exit_sig)
        real = real_st.get("总收益", 0.0)
        arr = np.array(rets)
        rnd_rows.append({
            "参数组": label, "真实收益": real,
            "随机均值": float(arr.mean()), "随机std": float(arr.std()),
            "随机最好": float(arr.max()), "随机最差": float(arr.min()),
            "分位": float((arr < real).mean()),
        })
        print(f"\n随机对照 [{label}]: 真实 {real:+.2%} | "
              f"随机均值 {arr.mean():+.2%} ± {arr.std():.2%} | "
              f"分位 {(arr < real).mean():.0%} | n={len(arr)}")

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / f"robust_{args.template}.parquet")
    res.write_parquet(out)
    if wf_rows:
        pl.DataFrame(wf_rows).write_parquet(
            str(out).replace(".parquet", "_wf.parquet"))
    pl.DataFrame(rnd_rows).write_parquet(
        str(out).replace(".parquet", "_random.parquet"))
    print(f"\n已保存 {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

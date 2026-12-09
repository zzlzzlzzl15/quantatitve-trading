"""形态策略的对照检验 —— 形态到底有没有选股能力?

## 要回答的问题

"2023 年那个形态突破策略回测回报很高" —— 但**任何**一个在 A 股上跑的
日频策略, 只要仓位不离谱, 长期都能跑出正的累计收益 (2015 年那波尤其如此)。
所以"回测回报高"本身**不能证明**形态有信息。

要证明形态有信息, 必须排除三个替代解释:

| 替代解释 | 对照组 | 排除方法 |
|---|---|---|
| 只是**择时**好 (2015 牛市起点) | 随机选股 | 同样信号日、同样持仓数、随机抽股票 |
| 只是**小盘/高换手**暴露 | 等权全池 | 同样的资金、随便买 |
| 只是**市场 beta** | 沪深300 | 超额收益 + t 统计 |

## 做法

1. 对每个策略模板跑 N 个随机种子 (random 对照), 得到**随机策略净值的分布**;
2. 把真实策略的超额收益放进这个分布里, 算出**分位数 (p-value)**;
3. 逐年重复 —— 因为本仓已经踩过 3 次 "全样本最优 → walk-forward 转负" 的坑
   (动量 / 持有期 / 波动阈值), 单一年度的显著不算数。

## 输出

`reports/pattern_events/control_{template}.parquet`
    seed, 总收益, 年化, 超额, 超额t, 逐年为正数 ...
`reports/pattern_events/control_summary.parquet`
    template, 策略超额, 随机均值, 随机95分位, 分位数, 判定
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


def run_one(bars, sig, template, params, cash, fill, start, end, seed,
            exit_sig=None):
    trades, nav_rows, nav = backtest(
        bars, sig, template, params, cash0=cash, fill=fill,
        start=start, end=end, seed=seed, exit_sig=exit_sig)
    bench = load_benchmark(start, end)
    excess = align_benchmark(nav, bench) if not bench.is_empty() else pl.DataFrame()
    st = stats_from_nav(nav, cash, excess)
    yt = yearly_table(nav, cash)
    pos_years = int((yt["收益"] > 0).sum()) if yt.height else 0
    return st, nav, yt, pos_years, trades


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="entry-signal,standard-bullish,"
                                          "entry-exit,screen-universe")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--cash", type=float, default=100_000.0)
    ap.add_argument("--fill", choices=["open", "close"], default="open")
    ap.add_argument("--n-seeds", type=int, default=20,
                    help="随机对照的种子数 (每个模板)")
    ap.add_argument("--signals", default=None)
    args = ap.parse_args()

    t0 = time.time()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else None

    sig_path = Path(args.signals) if args.signals else SIGNALS
    sig_all = pl.read_parquet(sig_path).with_columns(pl.col("date").cast(pl.Date))

    # 一次性载入全市场日K (所有模板共用, 省 IO)
    bars = load_bars(start, end, None)
    print(f"日K {bars.height} 行, {bars['symbol'].n_unique()} 只, "
          f"{time.time()-t0:.0f}s", flush=True)

    summary_rows: list[dict] = []
    all_random: dict[str, list[dict]] = {}

    for tname in args.templates.split(","):
        tname = tname.strip()
        if not tname:
            continue
        params = TEMPLATE_PARAMS[tname]
        sig = build_signal_index(sig_all, tname, params)
        exit_sig = sig_all if tname == "entry-exit" else None

        # 持仓标的范围
        syms = sorted(set(sig["symbol"].to_list())) if not sig.is_empty() else []
        if tname == "entry-exit":
            bearish_syms = set(
                sig_all.filter((pl.col("kind") == "standard")
                               & (pl.col("direction") == "bearish"))["symbol"].to_list())
            syms = sorted(set(sig["symbol"].to_list()) | bearish_syms)
        bars_t = bars.filter(pl.col("symbol").is_in(syms)) if syms else bars

        # ── 真实策略 ──
        st, nav, yt, pos_years, trades = run_one(
            bars_t, sig, tname, params, args.cash, args.fill, start, end,
            seed=20240101, exit_sig=exit_sig)
        real_excess = st.get("超额", 0.0)
        real_t = st.get("超额t", 0.0)
        real_ret = st.get("总收益", 0.0)
        print(f"\n[{tname}] 真实: 收益 {real_ret:+.2%} 超额 {real_excess:+.2%} "
              f"t={real_t:+.2f} 逐年为正 {pos_years}/{yt.height if yt.height else 0}",
              flush=True)

        # ── 随机对照 ──
        # ⚠️ 随机组必须与真实策略**参数完全一致** (仓位权重/持仓数/止损止盈/
        # 持有期), 只把"选哪只股票"换成随机 —— 否则对照不公平。
        rand_params = dict(params)
        rnd_rows: list[dict] = []
        for k in range(args.n_seeds):
            seed = 1000 + k * 7919
            r_st, r_nav, r_yt, r_pos, _ = run_one(
                bars_t, sig, "random", rand_params, args.cash, args.fill,
                start, end, seed=seed)
            rnd_rows.append({
                "template": tname, "seed": seed,
                "总收益": r_st.get("总收益", 0.0),
                "年化": r_st.get("年化", 0.0),
                "超额": r_st.get("超额", 0.0),
                "超额t": r_st.get("超额t", 0.0),
                "夏普": r_st.get("夏普", 0.0),
                "最大回撤": r_st.get("最大回撤", 0.0),
                "逐年为正": r_pos,
            })
            print(f"  随机 {k+1}/{args.n_seeds}: 收益 {r_st.get('总收益',0):+.2%} "
                  f"超额 {r_st.get('超额',0):+.2%}", flush=True)
        all_random[tname] = rnd_rows

        rnd = pl.DataFrame(rnd_rows)
        rnd_ret = rnd["总收益"].to_numpy()
        rnd_ex = rnd["超额"].to_numpy()
        # 分位数: 真实策略的收益在随机分布里的位置
        p_ret = float((rnd_ret < real_ret).mean())
        p_ex = float((rnd_ex < real_excess).mean())
        # 随机组自己的均值/标准差 —— 真实策略是否超出随机组的分布
        rnd_mean = float(rnd_ret.mean())
        rnd_std = float(rnd_ret.std())
        z = (real_ret - rnd_mean) / rnd_std if rnd_std > 0 else 0.0

        summary_rows.append({
            "template": tname,
            "策略收益": real_ret, "策略超额": real_excess, "策略超额t": real_t,
            "策略逐年为正": pos_years,
            "随机收益均值": rnd_mean, "随机收益std": rnd_std,
            "随机超额均值": float(rnd_ex.mean()),
            "随机最好": float(rnd_ret.max()),
            "收益分位": p_ret, "超额分位": p_ex, "z": z,
            "显著优于随机": bool(p_ret >= 0.95),
        })
        print(f"  → 随机组: 收益均值 {rnd_mean:+.2%} std {rnd_std:.2%} | "
              f"真实策略分位 {p_ret:.1%} | z={z:+.2f}", flush=True)

    out_dir = ROOT / "reports" / "pattern_events"
    if all_random:
        pl.DataFrame([r for v in all_random.values() for r in v]).write_parquet(
            out_dir / "control_random_runs.parquet")
    summ = pl.DataFrame(summary_rows)
    summ.write_parquet(out_dir / "control_summary.parquet")
    print(f"\n=== 对照检验汇总 ===")
    print(summ)
    with open(out_dir / "control_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {out_dir/'control_summary.parquet'}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

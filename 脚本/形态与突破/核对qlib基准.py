#!/usr/bin/env python3
"""核对 qlib 的**基准收益**与本仓的沪深300 数据。

## 为什么查这个

S19 随机对照跑出 年化 +31.60% (基准 -0.44%)。
但 qlib 报告的"基准年化 -0.44%"与本仓数据 (沪深300 同期 +3.13%) 对不上。
而且随机组在 **2024-09-30** 单日 +9.56% —— 那天是 A 股政策的暴涨日。

如果 qlib 的基准 (`bench` 列) 本身有问题, 那所有"超额"都是假的。

## 查什么

  1. qlib 的 bench 序列 vs 本仓 SH000300.csv 的日收益
  2. 逐日比对的差异分布, 找出最大的分歧日
  3. 2024-09-30 前后的逐日数据

## 输出

    reports/pattern_events/qlib_bench_check.json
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


def main() -> int:
    pats = sorted(glob.glob(str(ROOT / "mlruns" / "**" / "report_normal_1day.pkl"),
                            recursive=True),
                  key=lambda p: os.path.getmtime(p))
    df = pickle.load(open(pats[-1], "rb"))
    qlib_bench = df["bench"].to_numpy().astype(float)
    dates = df.index

    # 本仓的沪深300
    ip = ROOT / "data" / "akshare_cn_1d" / "SH000300.csv"
    idx = pd.read_csv(ip, usecols=["date", "close"])
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.set_index("date")["close"]
    mine = idx.reindex(dates)
    my_ret = mine.pct_change().fillna(0.0).to_numpy()

    print("=" * 88)
    print("qlib 基准 vs 本仓沪深300 —— 逐日核对")
    print("=" * 88)
    print(f"  qlib 基准年化 {np.prod(1+qlib_bench)**(244/len(qlib_bench))-1:+.2%}")
    print(f"  本仓沪深300   {np.prod(1+my_ret)**(244/len(my_ret))-1:+.2%}")
    print(f"  qlib 基准波动 {qlib_bench.std(ddof=1)*np.sqrt(244):.2%}")
    print(f"  本仓   波动   {my_ret.std(ddof=1)*np.sqrt(244):.2%}")
    print(f"  corr {np.corrcoef(qlib_bench, my_ret)[0,1]:+.4f}")

    diff = qlib_bench - my_ret
    print(f"\n  日收益差: 均值 {diff.mean():+.6f}  std {diff.std():.6f}  "
          f"|差|>1% 的天数 {(np.abs(diff)>0.01).sum()} / {len(diff)}")
    bad = np.argsort(-np.abs(diff))[:10]
    print("\n  分歧最大的 10 天:")
    for i in bad:
        print(f"    {dates[i].date()}  qlib {qlib_bench[i]:+.4%}  "
              f"本仓 {my_ret[i]:+.4%}  差 {diff[i]:+.4%}")

    # 2024-09-30 前后
    print("\n  2024-09-25 ~ 2024-10-10 逐日:")
    for d in dates:
        s = str(d.date())
        if "2024-09-25" <= s <= "2024-10-10":
            i = dates.get_loc(d)
            print(f"    {s}  qlib {qlib_bench[i]:+.4%}  本仓 {my_ret[i]:+.4%}")

    out = {
        "qlib_bench_cagr": float(np.prod(1 + qlib_bench) ** (244 / len(qlib_bench)) - 1),
        "my_bench_cagr": float(np.prod(1 + my_ret) ** (244 / len(my_ret)) - 1),
        "qlib_bench_vol": float(qlib_bench.std(ddof=1) * np.sqrt(244)),
        "my_bench_vol": float(my_ret.std(ddof=1) * np.sqrt(244)),
        "corr": float(np.corrcoef(qlib_bench, my_ret)[0, 1]),
        "n_days_diff_gt_1pct": int((np.abs(diff) > 0.01).sum()),
        "n_days": len(diff),
        "worst_disagreements": [
            {"date": str(dates[i].date()), "qlib": float(qlib_bench[i]),
             "mine": float(my_ret[i]), "diff": float(diff[i])}
            for i in bad
        ],
    }
    (ROOT / "reports/pattern_events/qlib_bench_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print("\n已保存 reports/pattern_events/qlib_bench_check.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

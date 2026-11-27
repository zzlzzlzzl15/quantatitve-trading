#!/usr/bin/env python3
"""临时 debug: 核对基准曲线口径差异."""
import glob
import os

import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLRUNS = os.path.join(PROJECT, "mlruns")

paths = sorted(glob.glob(os.path.join(MLRUNS, "*", "*", "artifacts", "portfolio_analysis", "report_normal_*.pkl")))
print("共", len(paths), "个 report")

for p in paths:
    exp = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p)))))
    meta = os.path.join(MLRUNS, exp, "meta.yaml")
    name = ""
    if os.path.exists(meta):
        for line in open(meta, encoding="utf-8"):
            if line.startswith("name:"):
                name = line.split("name:", 1)[1].strip()
                break
    df = pd.read_pickle(p)
    df = df.sort_index()
    b = df["bench"].astype(float)
    cum = (1 + b.fillna(0.0)).cumprod()
    print(
        f"{name:34s} {os.path.basename(p):26s} idx0={df.index[0].date()} "
        f"bench_nan={int(b.isna().sum())} cum_end={cum.iloc[-1]-1:+.4%}"
    )

# 与 random_baseline csv 对照
sdf = pd.read_csv(
    os.path.join(PROJECT, "reports", "random_baseline_真实信号(LightGBM).csv"),
    index_col=0, parse_dates=True,
)
b2 = sdf["bench"].astype(float)
print("\nrandom_baseline csv: bench_nan=", int(b2.isna().sum()),
      " cum_end=", f"{(1+b2.fillna(0.0)).cumprod().iloc[-1]-1:+.4%}",
      " idx0=", b2.index[0].date(), " first=", b2.iloc[0])
print("前3行:"); print(b2.head(3))

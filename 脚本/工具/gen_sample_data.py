"""生成一个小型合成行情数据集, 用于端到端验证 qlib 安装是否可用.

产出目录结构 (dump_bin.py 期望的格式):
    <out_dir>/<symbol>.csv   每行一天, 含 date 列 + OHLCV + factor
"""

import os
import sys

import numpy as np
import pandas as pd

SYMBOLS = ["SH600000", "SH600001", "SZ000001", "SZ000002", "SH601398"]
N_DAYS = 160
START = "2023-01-03"


def gen_one(symbol: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START, periods=N_DAYS)

    # 潜在因子: AR(1) 过程, 使其具备一定可学习性
    factor = np.zeros(N_DAYS)
    eps = rng.normal(0, 0.02, N_DAYS)
    for i in range(1, N_DAYS):
        factor[i] = 0.92 * factor[i - 1] + eps[i]

    # 价格 = 因子驱动的趋势 + 噪声
    ret = 0.0008 * factor + rng.normal(0, 0.012, N_DAYS)
    close = 10.0 * np.exp(np.cumsum(ret))

    open_ = close * (1 + rng.normal(0, 0.004, N_DAYS))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, N_DAYS)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, N_DAYS)))
    volume = rng.integers(1e6, 1e7, N_DAYS).astype(float)
    vwap = (high + low + close) / 3.0

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": np.round(open_, 4),
            "close": np.round(close, 4),
            "high": np.round(high, 4),
            "low": np.round(low, 4),
            "volume": volume,
            "vwap": np.round(vwap, 4),
            "factor": np.round(factor, 6),
        }
    )
    df["symbol"] = symbol
    return df


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/qlib_csv"
    os.makedirs(out_dir, exist_ok=True)
    for i, sym in enumerate(SYMBOLS):
        df = gen_one(sym, seed=1000 + i)
        df.to_csv(os.path.join(out_dir, f"{sym.lower()}.csv"), index=False)
    print(f"已生成 {len(SYMBOLS)} 个标的 x {N_DAYS} 个交易日 -> {out_dir}")


if __name__ == "__main__":
    main()

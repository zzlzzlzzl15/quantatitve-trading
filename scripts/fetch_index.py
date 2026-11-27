"""采集主要 A 股指数日线, 作为回测基准(benchmark).

qlib 回测需要 benchmark 标的做对比, 数据集里若没有 SH000300,
qlib 0.9.7 会回退到默认基准导致报错. 本脚本把指数补进同一份 CSV 目录.

指数无复权概念, factor 恒为 1.0; 指数无成交额, vwap 用均价近似.

用法:
    python scripts/fetch_index.py --out data/akshare_cn_1d
"""

import argparse
import os
import sys

import akshare as ak
import pandas as pd

# qlib 风格的代码 -> 新浪代码
INDEXES = {
    "SH000300": "sh000300",  # 沪深300
    "SH000905": "sh000905",  # 中证500
    "SH000001": "sh000001",  # 上证指数
    "SZ399006": "sz399006",  # 创业板指
    "SZ399001": "sz399001",  # 深证成指
}


def fetch_index(symbol: str) -> pd.DataFrame:
    df = ak.index_zh_daily_sina(symbol=symbol)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    out = pd.DataFrame(
        {
            "date": df["date"].dt.strftime("%Y-%m-%d"),
            "open": df["open"].to_numpy(dtype="float64"),
            "high": df["high"].to_numpy(dtype="float64"),
            "low": df["low"].to_numpy(dtype="float64"),
            "close": df["close"].to_numpy(dtype="float64"),
            "volume": df["volume"].to_numpy(dtype="float64"),
            # 指数无成交额, 用典型价近似均价; qlib 只用它算 VWAP 类因子
            "vwap": (
                df["high"].to_numpy(dtype="float64")
                + df["low"].to_numpy(dtype="float64")
                + df["close"].to_numpy(dtype="float64")
            )
            / 3.0,
            "factor": 1.0,
        }
    )
    return out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)


def main() -> int:
    p = argparse.ArgumentParser(description="采集指数日线作为回测基准")
    p.add_argument("--out", default="data/akshare_cn_1d", help="输出目录(与个股 CSV 同目录)")
    args = p.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    for name, sina in INDEXES.items():
        try:
            df = fetch_index(sina)
            path = os.path.join(out_dir, f"{name}.csv")
            df.to_csv(path, index=False)
            print(f"{name}: {len(df)} 行  {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}  -> {path}")
        except Exception as e:
            print(f"{name}: 失败 {type(e).__name__}: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

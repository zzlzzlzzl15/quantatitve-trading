"""验证 dump 出来的 qlib 二进制数据集可被正确读取.

用法: python scripts/verify_dumped.py <qlib_dir>
"""

import sys

import numpy as np
import pandas as pd

import qlib
from qlib.data import D


def main():
    qlib_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dump_test_qlib"
    qlib.init(provider_uri=qlib_dir, region="cn", expression_cache=None, dataset_cache=None)

    codes = sorted(D.list_instruments(D.instruments(market="all"), as_list=True))
    print(f"标的数: {len(codes)}")
    print(f"样例: {codes[:5]}")

    df = D.features(
        instruments=codes[:3],
        fields=["$open", "$high", "$low", "$close", "$volume", "$vwap", "$factor"],
        start_time="2017-01-01",
        end_time="2020-12-31",
    )
    print(f"\n特征表 shape: {df.shape}")
    print(df.head(6))
    print("\n各字段统计:")
    print(df.describe().T[["mean", "min", "max"]])

    # 关键校验 1: vwap 应落在 [low, high] 区间内(同一复权口径)
    bad = ((df["$vwap"] < df["$low"] - 1e-6) | (df["$vwap"] > df["$high"] + 1e-6)).sum()
    print(f"\nvwap 越界行数: {bad} / {len(df)}")

    # 关键校验 2: factor 不应为 NaN, 且必须 > 0 (qlib 回测按 trade_unit/factor 取整)
    print(f"factor NaN 数: {df['$factor'].isna().sum()}, 最小值: {df['$factor'].min():.4f}")

    # 关键校验 3: 前复权后不应有除权跳空
    ret = df["$close"].pct_change().abs()
    print(f"单日涨跌幅绝对值 > 11% 的比例(涨跌停外应极少): {(ret > 0.11).mean():.4%}")

    print("\n数据集读取验证完成")


if __name__ == "__main__":
    main()

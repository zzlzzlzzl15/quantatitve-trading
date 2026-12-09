#!/usr/bin/env python3
"""前视偏差的端到端实证: 检查训练样本里特征/label 各自对应哪一天的行情.

qlib 的 Ref(x, N) 语义(本脚本实测确认, 与 base.py 注释一致):
    N > 0  -> close[T-N]  (过去)
    N < 0  -> close[T+|N|] (未来)

需要确认两件事:
    1. label = Ref($close,-2)/Ref($close,-1)-1 在 T 日样本里对应
       (a) close[T-2]/close[T-1]  历史收益 -> 模型在"用今天预测昨天", 不可外推
       (b) close[T+1]/close[T+2]  未来收益 -> 正确
    2. 含 Ref($close,1) 的特征在 T 日样本里取到 close[T-1] 还是 close[T+1]

做法: 用真实 workflow 的 Alpha158 handler 取原始(未处理)样本, 逐值比对.
"""

import os

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")

import qlib  # noqa: E402
from qlib.contrib.data.handler import Alpha158  # noqa: E402

QLIB_DIR = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")

T0, T1 = "2021-01-01", "2021-02-01"
SYM = "SH600519"


def _col(df: pd.DataFrame, name: str):
    """从 MultiIndex 列里取出名为 name 的列."""
    for c in df.columns:
        if isinstance(c, tuple):
            if c[1] == name or c[0] == name:
                return df[c]
        elif c == name:
            return df[c]
    return None


def main() -> int:
    qlib.init(provider_uri=QLIB_DIR, region="cn")

    h = Alpha158(
        instruments=[SYM],
        start_time=T0,
        end_time=T1,
        infer_processors=[],
        learn_processors=[],
    )
    h.setup_data()
    df = h._data.reset_index().set_index("datetime")

    from qlib.contrib.data.loader import Alpha158DL

    cfg = Alpha158DL.get_feature_config()
    # get_feature_config 返回 (表达式列表, 特征名列表)
    expr_list, name_list = cfg
    expr_map = dict(zip(name_list, expr_list))

    label_col = next((c for c in df.columns if "LABEL" in str(c).upper()), None)
    print(f"样本列数: {len(df.columns)}   label 列: {label_col}")
    if label_col is None:
        print("!! 未找到 label 列, 打印列名:")
        print(list(df.columns))
        return 1

    ref1_feats = [n for n, e in expr_map.items() if "Ref($close, 1)" in str(e)]
    print(f"Alpha158 特征 {len(expr_map)} 个, 含 Ref($close,1) 的 {len(ref1_feats)} 个")
    print(f"  例: {ref1_feats[:8]}")

    from qlib.data import D

    raw_close = (
        D.features([SYM], ["$close"], start_time=T0, end_time=T1, freq="day")
        .reset_index()
        .set_index("datetime")
    )
    close = _col(raw_close, "$close").astype(float)

    print("\n" + "=" * 96)
    print("  [1] label 的时间对齐检查")
    print("=" * 96)
    lab = df[label_col]
    j = pd.DataFrame({"label": lab, "close": close}).dropna()
    j["past_-2_-1"] = j["close"].shift(2) / j["close"].shift(1) - 1  # close[T-2]/close[T-1]
    j["fut_+1_+2"] = j["close"].shift(-2) / j["close"].shift(-1) - 1  # close[T+2]/close[T+1]
    j["fut_0_+1"] = j["close"].shift(-1) / j["close"] - 1
    j["fut_+1_0"] = j["close"] / j["close"].shift(-1) - 1
    cmp = j.dropna()
    for cand in ["past_-2_-1", "fut_+1_+2", "fut_0_+1", "fut_+1_0"]:
        err = (cmp["label"] - cmp[cand]).abs().max()
        tag = "<<< 完全吻合" if err < 1e-5 else ""
        print(f"  label vs {cand:<12} 最大绝对误差 = {err:.3e}   {tag}")

    print("\n" + "=" * 96)
    print("  [2] 含 Ref($close,1) 特征的时间对齐检查")
    print("=" * 96)
    print("  用 CNTP5 = Mean($close>Ref($close,1), 5) 的定义反推:")
    print("    若 Ref($close,1) = close[T-1] -> 用过去算的 rolling mean 应吻合")
    print("    若 Ref($close,1) = close[T+1] -> 用未来算的 rolling mean 应吻合")
    ctp = _col(df, "CNTP5").astype(float)
    cmp2 = pd.DataFrame({"f": ctp, "close": close}).dropna()
    win = 5
    past_roll = (cmp2["close"] > cmp2["close"].shift(1)).rolling(win).mean()
    fut_roll = (cmp2["close"] > cmp2["close"].shift(-1)).rolling(win).mean()
    for tag, cand in [("过去 close[T-1]", past_roll), ("未来 close[T+1]", fut_roll)]:
        m = ~(np.isnan(cmp2["f"].values) | np.isnan(cand.values))
        err = np.abs(cmp2["f"].values[m] - cand.values[m]).max()
        print(f"    与 {tag:<16} 构造的 CNTP5 最大误差 = {err:.2e}   "
              f"{'<<< 吻合' if err < 1e-6 else ''}")
    print(f"    (表达式: {expr_map['CNTP5']})")

    print("\n" + "=" * 96)
    print("  [3] 关键相关性")
    print("=" * 96)
    print(f"  corr(label, past_-2_-1) = {cmp['label'].corr(cmp['past_-2_-1']):.6f}")
    print(f"  corr(label, fut_+1_+2)  = {cmp['label'].corr(cmp['fut_+1_+2']):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

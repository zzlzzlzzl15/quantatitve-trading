#!/usr/bin/env python3
"""随机信号对照实验: 判定策略的超额收益是「模型 alpha」还是「数据/股票池问题」.

原理:
    策略和对照组的**股票池、交易成本、调仓规则、成交假设完全相同**,
    唯一区别是打分信号:
      - 真实信号: LightGBM 预测的 pred.pkl
      - 随机信号: 每个交易日在横截面上把分数随机打乱(保留每日候选集与分布)
    如果随机信号也能跑出接近的收益, 说明收益来自股票池/数据, 而不是模型.

同时跑一个「反转信号」对照: 把真实分数取负, 用来验证模型确实在捕捉方向性信息.

用法:
    python 脚本/工具/run_random_baseline.py
"""

from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
sys.path.insert(0, os.path.join(PROJECT, "scripts"))

QLIB_DIR = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")

# LightGBM+Alpha158 的 run 目录(取最新一次)
LIGHTGBM_RUN = (
    "mlruns/326672782238637665/ff578e8885824ca59c3737c97c60f498"
)

BT_START = "2020-01-02"
BT_END = "2026-11-17"

EXCHANGE_KWARGS = {
    "limit_threshold": 0.095,
    "deal_price": "close",
    "open_cost": 0.0005,
    "close_cost": 0.0015,
    "min_cost": 5,
}


def nw_t(x: np.ndarray, lag: int = 5) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < lag + 5:
        return float("nan")
    mu = x.mean()
    lrv = float(((x - mu) ** 2).mean())
    for l in range(1, lag + 1):
        lrv += 2.0 * (1.0 - l / (lag + 1.0)) * float(((x[l:] - mu) * (x[:-l] - mu)).mean())
    if lrv <= 0:
        return float("nan")
    return float(mu / np.sqrt(lrv / n))


def run_backtest(signal: pd.DataFrame, tag: str) -> pd.DataFrame:
    """用给定信号跑一遍与官方 benchmark 完全一致的回测配置."""
    import qlib
    from qlib.backtest import backtest

    qlib.init(provider_uri=QLIB_DIR, region="cn", expression_cache=None, dataset_cache=None)

    strategy = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy.signal_strategy",
        "kwargs": {
            "signal": signal,
            "topk": 50,
            "n_drop": 5,
        },
    }
    executor = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    print(f"\n>>> 回测: {tag}")
    port, _ = backtest(
        start_time=BT_START,
        end_time=BT_END,
        strategy=strategy,
        executor=executor,
        benchmark="SH000300",
        account=100000000,
        exchange_kwargs=EXCHANGE_KWARGS,
    )
    # backtest() 返回 PORT_METRIC = {"1day": (report_df, positions)}
    key = list(port.keys())[0]
    df = port[key][0]
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    print(f"    report 列: {list(df.columns)}")
    return df


def summarize(df: pd.DataFrame, tag: str) -> dict:
    # 口径与 analyze_periods.py 保持一致:
    #   account = 已扣手续费的真实净值 -> pct_change() 是可实现的净收益(主口径)
    #   return  = 毛收益(不含手续费), 仅作对照
    acct = df["account"].astype(float)
    r = acct.pct_change().fillna(0.0)
    gross = df["return"].astype(float)
    b = df["bench"].astype(float)
    cum = (1 + r).cumprod()
    total = cum.iloc[-1] - 1
    years = len(r) / 252
    ann = (1 + total) ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(252)
    dd = (cum / cum.cummax() - 1).min()
    ex = (r - b).dropna()
    te = ex.std(ddof=1) * np.sqrt(252)
    out = {
        "方案": tag,
        "累计收益": total,
        "年化收益": ann,
        "年化波动": vol,
        "夏普": (r.mean() * 252) / vol,
        "最大回撤": dd,
        "跟踪误差": te,
        "信息比率": (ex.mean() * 252) / te,
        "超额NW-t": nw_t(ex.to_numpy()),
        "超额累计": (1 + ex).cumprod().iloc[-1] - 1,
        "毛年化收益": (1 + gross).prod() ** (1 / years) - 1,
    }
    if "turnover" in df.columns:
        out["年化换手"] = df["turnover"].astype(float).mean() * 252
    return out


def main() -> int:
    import qlib

    pred_path = os.path.join(PROJECT, LIGHTGBM_RUN, "artifacts", "pred.pkl")
    if not os.path.exists(pred_path):
        print(f"找不到 {pred_path}")
        return 1
    pred = pd.read_pickle(pred_path)
    print(f"pred.pkl: {pred.shape}, index names={pred.index.names}, columns={list(pred.columns)}")

    # qlib 的 pred 是 MultiIndex(datetime, instrument) + 'score' 列
    if isinstance(pred, pd.DataFrame):
        df = pred.copy()
    else:
        df = pred.to_frame("score")
    if "score" not in df.columns:
        df.columns = ["score"]
    df = df.sort_index()

    # ---- 构造三种信号 ----
    # 1) 真实信号
    real = df.copy()

    # 2) 随机信号: 逐日横截面打乱(保持每日候选集完全一致)
    rng = np.random.default_rng(20261119)
    rand = df.copy()
    vals = rand["score"].to_numpy(copy=True)
    # 按日期分组打乱
    dates = rand.index.get_level_values(0)
    uniq = pd.unique(dates)
    pos = 0
    for d in uniq:
        n = (dates == d).sum()
        chunk = vals[pos : pos + n]
        rng.shuffle(chunk)
        vals[pos : pos + n] = chunk
        pos += n
    rand["score"] = vals

    # 3) 反转信号: 真实分数取负
    inv = df.copy()
    inv["score"] = -inv["score"].to_numpy()

    results = []
    for tag, sig in [("真实信号(LightGBM)", real), ("随机信号", rand), ("反转信号", inv)]:
        port = run_backtest(sig, tag)
        results.append(summarize(port, tag))
        out = port.copy()
        out.to_csv(
            os.path.join(PROJECT, "reports", f"random_baseline_{tag}.csv"), encoding="utf-8-sig"
        )

    # 4) 股票池基准: 等权持有全部 300 只(不做任何选股)
    #    用来拆分:  策略 - 真实沪深300 = 股票池偏差 + 选股alpha
    #              策略 - 等权300只  = 纯选股alpha
    #
    #    数据源统一用 reports/attribution.csv 的 "C 等权csi300快照" 列:
    #    那里是唯一同时满足 起点与 qlib bench 对齐 / 停牌日按 0 收益计入 /
    #    区间内退市按 -100% 清算 的等权口径, 直接复用可避免两处数字漂移.
    attr_path = os.path.join(PROJECT, "reports", "attribution.csv")
    if os.path.exists(attr_path):
        adf = pd.read_csv(attr_path, index_col=0, parse_dates=True)
        col = "C 等权csi300快照"
        if col in adf.columns:
            ewr = adf[col].astype(float)
            bench_path = None
            for t in ["真实信号(LightGBM)"]:
                p = os.path.join(PROJECT, "reports", f"random_baseline_{t}.csv")
                if os.path.exists(p):
                    bench_path = p
            if bench_path:
                bdf = pd.read_csv(bench_path, index_col=0, parse_dates=True)
                bser = bdf["bench"].astype(float)
                j = pd.concat([ewr, bser], axis=1, join="inner").dropna()
                ewr, bser = j.iloc[:, 0], j.iloc[:, 1]
                cum = (1 + ewr).cumprod()
                years = len(ewr) / 252
                ex = ewr - bser
                te = ex.std(ddof=1) * np.sqrt(252)
                results.append(
                    {
                        "方案": "等权持有300只(股票池)",
                        "累计收益": cum.iloc[-1] - 1,
                        "年化收益": (1 + cum.iloc[-1] - 1) ** (1 / years) - 1,
                        "年化波动": ewr.std(ddof=1) * np.sqrt(252),
                        "夏普": (ewr.mean() * 252) / (ewr.std(ddof=1) * np.sqrt(252)),
                        "最大回撤": (cum / cum.cummax() - 1).min(),
                        "跟踪误差": te,
                        "信息比率": (ex.mean() * 252) / te,
                        "超额NW-t": nw_t(ex.to_numpy()),
                        "超额累计": (1 + ex).cumprod().iloc[-1] - 1,
                        "毛年化收益": float("nan"),
                        "年化换手": float("nan"),
                    }
                )

    res = pd.DataFrame(results).set_index("方案")
    print("\n" + "=" * 130)
    print("  随机信号对照实验结果 (净收益口径, 已扣手续费)")
    print("=" * 130)
    print(res.to_string(float_format=lambda x: f"{x:>11.4f}"))
    print("=" * 130)
    res.to_csv(os.path.join(PROJECT, "reports", "random_baseline.csv"), encoding="utf-8-sig")

    print("\n判读:")
    for t in res.index:
        row = res.loc[t]
        sig = "显著" if abs(row["超额NW-t"]) >= 2 else "不显著"
        print(f"  {t:<24} 年化 {row['年化收益']:>+7.2%}  IR {row['信息比率']:>6.2f}  "
              f"超额NW-t {row['超额NW-t']:>6.2f} ({sig})")
    if "随机信号" in res.index and "真实信号(LightGBM)" in res.index:
        print(
            f"\n  真实信号 IR={res.loc['真实信号(LightGBM)','信息比率']:.3f} vs "
            f"随机信号 IR={res.loc['随机信号','信息比率']:.3f}"
        )
    if "等权持有300只(股票池)" in res.index and "真实信号(LightGBM)" in res.index:
        a = res.loc["真实信号(LightGBM)", "年化收益"]
        b = res.loc["等权持有300只(股票池)", "年化收益"]
        print(f"  策略年化 {a:+.2%} - 等权300只年化 {b:+.2%} = 选股alpha {a-b:+.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

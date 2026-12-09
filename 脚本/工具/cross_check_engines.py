"""交叉验证: qlib step 引擎 vs 向量化引擎(修复后) 的时点口径是否一致.

背景:
    全项目统一口径 = 因子数据日 T -> T+1 收盘成交 -> 持仓吃到 bar [T+1, T+2].
    两条链路的实现方式不同:
      - qlib step 引擎: 策略在 D 日取 signal[D-1](``get_step_time(trade_step, shift=1)``),
        因此**传入未滞后的原始信号**即可, qlib 自己完成 T->T+1;
      - 向量化引擎: 没有 qlib 的 shift, 必须在信号层**先滞后 1 个交易日**
        (即 QuantMind 的 _lag_signal_frame 用 qlib 交易日历做的那一步).
    若两边口径一致, 则 report["return"](均为毛收益)序列应高度相关,
    且年化/夏普处于同一量级; 若差一根 bar, 相关性会明显下降.

用法:
    .venv/bin/python 脚本/工具/cross_check_engines.py
"""

from pathlib import Path
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
QM = os.path.join(PROJECT, "external", "QuantMind")
QLIB_DIR = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")

sys.path.insert(0, QM)

BT_START = "2020-01-02"
BT_END = "2026-11-17"
TOPK = 50
N_DROP = 5

# 与 workflows/*.yaml / check_signal_timing.py 保持一致的成交与成本假设
EXCHANGE_KWARGS = {
    "limit_threshold": 0.095,
    "deal_price": "close",
    "open_cost": 0.0005,
    "close_cost": 0.0015,
    "min_cost": 5,
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_pred() -> pd.DataFrame:
    import glob

    cands = sorted(
        glob.glob(os.path.join(PROJECT, "mlruns", "*", "*", "artifacts", "pred.pkl")),
        key=os.path.getmtime, reverse=True,
    )
    if not cands:
        raise SystemExit("找不到 pred.pkl")
    df = pd.read_pickle(cands[0])
    if isinstance(df, pd.Series):
        df = df.to_frame("score")
    if "score" not in df.columns:
        df.columns = ["score"]
    df.index = df.index.set_names(["datetime", "instrument"])
    log(f"信号: {os.path.relpath(cands[0], PROJECT)}  记录数={len(df)}")
    return df


def run_qlib(signal: pd.DataFrame) -> pd.DataFrame:
    """qlib step 引擎: 传入**未滞后**的原始信号, 由 qlib 自己 shift=1."""
    from qlib.backtest import backtest

    strategy = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy.signal_strategy",
        "kwargs": {"signal": signal, "topk": TOPK, "n_drop": N_DROP},
    }
    executor = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    port, _ = backtest(
        start_time=BT_START,
        end_time=BT_END,
        strategy=strategy,
        executor=executor,
        benchmark="SH000300",
        account=100000000,
        exchange_kwargs=EXCHANGE_KWARGS,
    )
    report = port[list(port.keys())[0]][0].copy()
    report.index = pd.to_datetime(report.index)
    return report


def run_vectorized(signal: pd.DataFrame, lag_days: int = 1) -> pd.DataFrame:
    """向量化引擎: 先用 qlib 交易日历把信号滞后 lag_days 个交易日, 再喂给引擎.

    lag_days=1 是标准口径(T 算因子 -> T+1 交易);
    lag_days=0 是前视一根 bar(因子当天就成交);
    lag_days=2 是保守一根 bar(多等一天).
    """
    from qlib.data import D

    from backend.shared.vectorized_backtest.engine import (
        VectorizedBacktestConfig,
        VectorizedBacktestEngine,
    )

    cal = pd.DatetimeIndex(pd.to_datetime(D.calendar(freq="day"))).normalize()
    sig = signal.copy()
    dates = pd.DatetimeIndex(sig.index.get_level_values("datetime")).normalize()
    pos = np.asarray(cal.searchsorted(dates, side="right")) - 1
    tgt = pos + int(lag_days)
    ok = (pos >= 0) & (tgt < len(cal))
    mapped = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    mapped[ok] = cal[tgt[ok]].to_numpy()
    sig.index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex(mapped), sig.index.get_level_values("instrument")],
        names=["datetime", "instrument"],
    )
    sig = sig[sig.index.get_level_values("datetime").notna()].sort_index()

    instruments = sorted(sig.index.get_level_values("instrument").unique())
    prices = D.features(instruments, ["$close", "$change"],
                        start_time=BT_START, end_time=BT_END, freq="day")
    prices = prices.dropna(subset=["$close"], how="all")

    cfg = VectorizedBacktestConfig(initial_capital=100000000.0, topk=TOPK,
                                   commission=0.0005, slippage=0.0, sell_cost=0.0015)
    res = VectorizedBacktestEngine(cfg).run_backtest(sig, prices)
    if not res.success:
        raise SystemExit(f"向量化引擎失败: {res.error_message}")
    return res.portfolio_dict["report"]


def summarize(rep: pd.DataFrame, label: str) -> dict:
    acct = rep["account"].astype(float)
    net = acct.pct_change().dropna()
    cum = acct / acct.iloc[0]
    dd = cum / cum.cummax() - 1.0
    years = max((acct.index[-1] - acct.index[0]).days / 365.25, 0.01)
    ann = float((acct.iloc[-1] / acct.iloc[0]) ** (1 / years) - 1)
    vol = float(net.std(ddof=1) * np.sqrt(252))
    return {
        "引擎": label,
        "样本": len(acct),
        "年化": ann,
        "年化波动": vol,
        "夏普": ann / vol if vol > 0 else np.nan,
        "最大回撤": float(dd.min()),
        "总收益": float(acct.iloc[-1] / acct.iloc[0] - 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="qlib step 引擎 vs 向量化引擎 口径交叉验证")
    ap.add_argument("--out", default=os.path.join(PROJECT, "reports",
                                                  "engine_cross_check.csv"))
    args = ap.parse_args()

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import qlib

    qlib.init(provider_uri=QLIB_DIR, region="cn")
    signal = load_pred()

    log("跑 qlib step 引擎(原始信号, qlib 自己 shift=1) ...")
    rep_q = run_qlib(signal)
    log(f"  qlib report 行数={len(rep_q)}  列={list(rep_q.columns)[:6]}")

    # --- 反事实对照: 故意差一根 bar, 证明"相关系数"这个判据是有区分力的 ---
    variants = {}
    for lag, tag in [(1, "向量化(滞后1日, 标准口径)"), (0, "向量化(不滞后, 前视1根bar)"),
                     (2, "向量化(滞后2日, 保守1根bar)")]:
        log(f"跑{tag} ...")
        variants[tag] = run_vectorized(signal, lag_days=lag)

    common = rep_q.index
    for rep_v in variants.values():
        common = common.intersection(rep_v.index)
    rq = rep_q.loc[common, "return"].astype(float)

    rows = [summarize(rep_q, "qlib step")]
    corr_rows = []
    for tag, rep_v in variants.items():
        rv = rep_v.loc[common, "return"].astype(float)
        nq = rep_q.loc[common, "account"].astype(float).pct_change().dropna()
        nv = rep_v.loc[common, "account"].astype(float).pct_change().dropna()
        rows.append(summarize(rep_v, tag))
        corr_rows.append({
            "变体": tag,
            "毛收益相关": float(rq.corr(rv)),
            "净收益相关": float(nq.corr(nv)),
        })
    df = pd.DataFrame(rows)
    log("")
    log(df.to_string(index=False))
    log("")
    cdf = pd.DataFrame(corr_rows)
    log("与 qlib step 引擎的日收益相关性:")
    log(cdf.to_string(index=False))
    log(f"共同交易日 = {len(common)}")

    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)
    detail = pd.DataFrame({"qlib_return": rq})
    for tag, rep_v in variants.items():
        detail[tag] = rep_v.loc[common, "return"].astype(float)
    detail.to_csv(args.out.replace(".csv", "_daily.csv"), encoding="utf-8-sig")
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    cdf.to_csv(args.out.replace(".csv", "_corr.csv"), index=False, encoding="utf-8-sig")
    log(f"\n输出 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

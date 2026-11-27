"""真实 A 股数据集端到端验证.

流程: qlib.init -> 表达式引擎 -> Alpha158 -> LightGBM -> Topk 回测 -> 风险分析

数据由 scripts/fetch_akshare_data.py + scripts/fetch_index.py 采集,
经 scripts/dump_bin.py 转储为 qlib 二进制格式.

注意: 全市场 5000+ 只股票 x 12 年 x 158 特征会把内存打爆,
因此默认只取"样本完整"的股票池(早上市、近期仍活跃)的前 N 只.

用法:
    .venv/bin/python scripts/verify_real.py [qlib_dir] [--stocks 500]
"""

import argparse
import os
import sys

# mlflow 3.x 默认拒绍 FileStore, 而 qlib 0.9.7 的 Recorder 只能用文件存储.
# 不依赖 venv activate 脚本, 在这里显式声明, 保证直接调用 python 也能跑.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import numpy as np
import pandas as pd

import qlib
from qlib.backtest import backtest
from qlib.backtest.executor import SimulatorExecutor
from qlib.backtest.signal import ModelSignal
from qlib.contrib.data.handler import Alpha158
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.model.gbdt import LGBModel
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D
from qlib.data.dataset import DatasetH

SEGMENTS = {
    "train": ("2015-01-05", "2020-12-31"),
    "valid": ("2021-01-04", "2023-12-29"),
    "test": ("2024-01-02", "2026-11-17"),
}
EXPR = ["$close/Ref($close, 1)-1", "$high/$low", "Mean($close, 5)/$close", "$vwap/$close"]


def step(msg: str) -> None:
    print(f"\n>>> {msg}", flush=True)


def pick_universe(uri: str, max_stocks: int) -> list:
    """取样本完整的股票池: 2015 年前已上市, 且 2026 年仍有数据.

    从 instruments/all.txt 读起止日期做粗筛(避免对全市场做 features 扫描
    产生 GB 级 DataFrame), 再用小窗口算一次实际交易覆盖率剔除长期停牌股.
    """
    inst_file = os.path.join(uri, "instruments", "all.txt")
    candidates = []
    with open(inst_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            code, start, end = parts[0], parts[1], parts[2]
            if code.startswith(("SH000", "SZ399", "BJ920")):
                continue  # 指数 / 北交所新股不参与
            if start <= "2015-01-05" and end >= "2026-01-01":
                candidates.append(code)
    if not candidates:
        return []

    # 实际交易覆盖率: 要求最近两年至少 60% 的交易日有数据
    probe = D.features(
        instruments=candidates,
        fields=["$close"],
        start_time="2024-01-02",
        end_time="2026-11-17",
        freq="day",
    )
    # D.features 的 index 是 (instrument, datetime) MultiIndex, 需展开成按标的聚合
    cov = probe.notna().sum(axis=1)
    if isinstance(cov.index, pd.MultiIndex):
        cov.index = cov.index.get_level_values(0)
    n_days = max(len(probe.columns), 1)
    coverage = {code: float(v) / n_days for code, v in cov.items()}
    ok = [c for c in candidates if coverage.get(c, 0.0) >= 0.6]
    ok.sort(key=lambda c: -coverage.get(c, 0.0))
    return ok[:max_stocks]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("qlib_dir", nargs="?", default="~/.qlib/qlib_data/cn_data_akshare")
    ap.add_argument("--stocks", type=int, default=500, help="训练股票池大小")
    ap.add_argument("--topk", type=int, default=30, help="持仓只数")
    args = ap.parse_args()

    uri = os.path.abspath(os.path.expanduser(args.qlib_dir))

    step("1. qlib.init")
    qlib.init(provider_uri=uri, region="cn", expression_cache=None, dataset_cache=None)
    print(f"   provider_uri = {uri}")

    step("2. 表达式引擎 D.features")
    df = D.features(
        ["SH600000", "SZ000001"], EXPR, start_time="2026-09-01", end_time="2026-11-17", freq="day"
    )
    print(f"   特征矩阵 shape={df.shape}")
    print(df.tail(3).to_string())
    assert not df.empty, "特征为空"

    step("3. 选股: 筛选样本完整的股票池")
    universe = pick_universe(uri, args.stocks)
    print(f"   股票池大小 = {len(universe)}  样例 = {universe[:5]}")

    step("4. Alpha158 特征工程 + LightGBM 训练")
    handler = Alpha158(
        instruments=universe,
        start_time=SEGMENTS["train"][0],
        end_time=SEGMENTS["test"][1],
        infer_processors=[],
        learn_processors=["DropnaLabel"],
    )
    dataset = DatasetH(handler, segments=SEGMENTS)
    print(f"   特征列数 = {len(handler.fetch().columns)}")

    model = LGBModel(
        loss="mse",
        num_leaves=63,
        learning_rate=0.05,
        n_estimators=300,
        early_stopping_rounds=30,
    )
    model.fit(dataset)
    pred = model.predict(dataset, segment="test")
    print(f"   训练完成, 测试集预测样本数 = {len(pred)}, 预测均值 = {pred.mean():.6f}")

    step("5. 回测 TopkDropoutStrategy")
    strategy = TopkDropoutStrategy(
        topk=args.topk,
        n_drop=10,
        signal=ModelSignal(model, dataset),
        hold_thresh=20,
    )
    report, _ = backtest(
        start_time=SEGMENTS["test"][0],
        end_time=SEGMENTS["test"][1],
        strategy=strategy,
        executor=SimulatorExecutor(
            time_per_step="day",
            generate_portfolio_metrics=True,
            verbose=False,
            report_kwargs={"indicator_analysis": True, "show_indicator": True},
        ),
        account=10000000,
        benchmark="SH000300",
        exchange_kwargs={"open_cost": 0.0005, "close_cost": 0.0015, "min_cost": 5},
    )
    freq_key = next(iter(report))
    pm_df, positions = report[freq_key]
    print(f"   组合指标行数 = {len(pm_df)}, 持仓记录数 = {len(positions)}")
    cols = [c for c in ("account", "return", "bench") if c in pm_df.columns]
    print(pm_df[cols].tail(5).to_string())

    step("6. 风险分析")
    analysis = risk_analysis(pm_df["return"], N=250, freq="day")
    print(analysis.to_string())

    if "bench" in pm_df.columns:
        bench = risk_analysis(pm_df["bench"], N=250, freq="day")
        print("\n基准(沪深300)对比:")
        print(bench.to_string())

    print("\n" + "=" * 60)
    print("真实 A 股数据集端到端验证通过")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
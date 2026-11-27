"""qlib 安装端到端验证脚本.

依次验证: 初始化 -> 表达式引擎 -> Alpha158 特征 -> LightGBM 训练 -> 回测 -> 风险分析.
依赖合成数据集 ~/.qlib/qlib_data/synth_data, 可用 scripts/gen_sample_data.py + dump_bin.py 生成.

用法: .venv/bin/python scripts/verify_qlib.py
"""

import os
import shutil
import sys

# mlflow 3.x 默认拒绍 FileStore, 而 qlib 0.9.7 的 Recorder 只能用文件存储.
# 不依赖 venv activate 脚本, 在这里显式声明, 保证直接调用 python 也能跑.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import qlib
import pandas as pd
from qlib.backtest import backtest
from qlib.backtest.executor import SimulatorExecutor
from qlib.backtest.signal import ModelSignal
from qlib.contrib.data.handler import Alpha158
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.model.gbdt import LGBModel
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D
from qlib.data.dataset import DatasetH

PROVIDER = "synth_data"
URI = f"~/.qlib/qlib_data/{PROVIDER}"

EXPR = ["$close/Ref($close, 1)-1", "$high/$low", "Mean($close, 5)/$close"]
SEGMENTS = {
    "train": ("2023-01-03", "2023-05-15"),
    "valid": ("2023-05-15", "2023-06-01"),
    "test": ("2023-06-01", "2023-06-30"),
}
TEST_START, TEST_END = "2023-06-01", "2023-06-30"


def step(msg: str) -> None:
    print(f"\n>>> {msg}", flush=True)


def main() -> int:
    step("1. qlib.init")
    qlib.init(provider_uri=URI, region="cn", expression_cache=None, dataset_cache=None)
    print("   初始化完成")

    step("2. 表达式引擎 D.features")
    df = D.features(
        ["SH600000", "SZ000001"], EXPR, start_time="2023-02-01", end_time="2023-06-30", freq="day"
    )
    print(f"   特征矩阵 shape={df.shape}")
    print(df.head(3).to_string())
    assert not df.empty, "特征为空"

    step("3. Alpha158 特征工程 + LightGBM 训练")
    handler = Alpha158(
        instruments="all",
        start_time="2023-01-03",
        end_time="2023-06-30",
        infer_processors=[],
        learn_processors=["DropnaLabel"],
    )
    dataset = DatasetH(handler, segments=SEGMENTS)
    print(f"   特征列数={len(handler.fetch().columns)}, 数据分段={list(dataset.segments)}")

    model = LGBModel(loss="mse", num_leaves=15, learning_rate=0.05, n_estimators=60)
    model.fit(dataset)
    pred = model.predict(dataset, segment="test")
    print(f"   训练完成, 测试集预测样本数={len(pred)}, 预测均值={pred.mean():.6f}")

    step("4. 回测 TopkDropoutStrategy")
    strategy = TopkDropoutStrategy(
        topk=2,
        n_drop=1,
        signal=ModelSignal(model, dataset),
        hold_thresh=5,
    )
    report, _ = backtest(
        start_time=TEST_START,
        end_time=TEST_END,
        strategy=strategy,
        executor=SimulatorExecutor(
            time_per_step="day",
            generate_portfolio_metrics=True,
            verbose=False,
            report_kwargs={"indicator_analysis": True, "show_indicator": True},
        ),
        account=1000000,
        # qlib 0.9.7 的 benchmark=None 会回退到默认 SH000300, 故用合成数据中的标的
        benchmark="SH600000",
        exchange_kwargs={"open_cost": 0.0005, "close_cost": 0.0015, "min_cost": 5},
    )
    # qlib 0.9.7: portfolio_dict 以频率为键(如 "1day"), 值为 (组合指标 DataFrame, 持仓 dict)
    freq_key = next(iter(report))
    pm_df, positions = report[freq_key]
    print(f"   组合指标行数={len(pm_df)}, 持仓记录数={len(positions)}")
    cols = [c for c in ("account", "return", "bench") if c in pm_df.columns]
    print(pm_df[cols].tail(3).to_string())

    step("5. 风险分析")
    # qlib 0.9.7 的 risk_analysis 接收日收益 Series, 返回单列 DataFrame("risk")
    analysis = risk_analysis(pm_df["return"], N=5, freq="day")
    print(analysis.to_string())

    print("\n" + "=" * 60)
    print("全部通过: qlib 安装完整可用 (数据层/特征/模型/回测/评估)")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())

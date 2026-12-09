#!/usr/bin/env python3
"""给 mlruns 里的每个 run 打上可读名称, 方便在 mlflow 界面上直接对比.

qlib 的 Recorders 后端就是 mlflow, 每次 qrun 都会在 mlruns/<exp_id>/<run_id> 下
留下 artifacts(每日 report / IC 序列) 与 metrics(年化收益 / IR / IC / ICIR ...).

但默认 run_name 全是 "mlflow_recorder", 在界面上无法区分. 这里把 run_name
改成 "模型+特征集 调仓频率", 并额外打 "模型" / "调仓频率" 两个标签, 便于
在 mlflow UI 里按标签筛选对比.

用法:
    python 脚本/工具/label_mlflow_runs.py
"""

from pathlib import Path
import sys
import glob
import os

from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
MLRUNS = os.path.join(PROJECT, "mlruns")

NAME_MAP = {
    "bench_lightgbm_a158": ("LightGBM+Alpha158", "日频"),
    "bench_lightgbm_a158_freq1d": ("LightGBM+Alpha158", "日频"),
    "bench_lightgbm_a158_freq2d": ("LightGBM+Alpha158", "2日频"),
    "bench_lightgbm_a158_freq5d": ("LightGBM+Alpha158", "周频(5日)"),
    "bench_lightgbm_a158_freq10d": ("LightGBM+Alpha158", "10日频"),
    "bench_lightgbm_a158_freqweek": ("LightGBM+Alpha158", "周频"),
    "bench_lightgbm_a158_freqmonth": ("LightGBM+Alpha158", "月频"),
    "bench_lightgbm_a158_freq20d": ("LightGBM+Alpha158", "月频(20日)"),
    "bench_xgboost_a158": ("XGBoost+Alpha158", "日频"),
    "bench_catboost_a158": ("CatBoost+Alpha158", "日频"),
    "bench_linear_a158": ("Linear+Alpha158", "日频"),
    "bench_doubleensemble_a158": ("DoubleEnsemble+Alpha158", "日频"),
    "bench_lightgbm_a360": ("LightGBM+Alpha360", "日频"),
    "bench_xgboost_a360": ("XGBoost+Alpha360", "日频"),
    "bench_catboost_a360": ("CatBoost+Alpha360", "日频"),
    "bench_doubleensemble_a360": ("DoubleEnsemble+Alpha360", "日频"),
    "bench_mlp_a158": ("MLP+Alpha158", "日频"),
    "bench_tcn_a158": ("TCN+Alpha158", "日频"),
    "bench_transformer_a158": ("Transformer+Alpha158", "日频"),
    "bench_localformer_a158": ("Localformer+Alpha158", "日频"),
}


def main() -> int:
    client = MlflowClient(tracking_uri=f"file://{MLRUNS}")
    n = 0
    for exp_name, (model, freq) in NAME_MAP.items():
        e = client.get_experiment_by_name(exp_name)
        if e is None:
            continue
        runs = client.search_runs(
            [e.experiment_id], order_by=["attributes.start_time DESC"]
        )
        for r in runs:
            label = f"{model} {freq}" if model != "LightGBM+Alpha158" or freq != "日频" else model
            try:
                client.set_tag(r.info.run_id, "mlflow.runName", label)
            except Exception as exc:
                print(f"  set_tag 失败 {label}: {exc}")
            for k, v in (("模型", model), ("调仓频率", freq)):
                try:
                    client.set_tag(r.info.run_id, k, v)
                except Exception:
                    pass
            n += 1
        try:
            client.set_experiment_tag(e.experiment_id, "模型", model)
            client.set_experiment_tag(e.experiment_id, "调仓频率", freq)
        except Exception:
            pass
    print(f"已为 {n} 个 run 设置可读名称")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

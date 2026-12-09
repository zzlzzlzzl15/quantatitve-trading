"""批量跑 qlib 官方 benchmark workflow 并汇总对比结果.

流程: 适配官方 YAML -> qrun 执行 -> 解析日志中的 IC / 回测指标 -> 汇总表.

官方基准见 https://github.com/microsoft/qlib/tree/main/examples/benchmarks
其 README 给出了各模型在 CSI300 上的官方结果(Alpha158 数据集), 可用于对照.

用法:
    python 脚本/工具/run_benchmarks.py --models lightgbm_a158,doubleensemble_a158
    python 脚本/工具/run_benchmarks.py --all
"""

from pathlib import Path
import argparse
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
# 官方 benchmark 配置所在目录(克隆 microsoft/qlib 后位于 examples/benchmarks)
GHTEST = os.environ.get(
    "QLIB_BENCH_DIR", "/tmp/ghtest/examples/benchmarks"
)

# name -> (官方 YAML 相对路径, 展示名)
MODELS = {
    # --- 表格模型(GBTD 系) ---
    "lightgbm_a158": ("LightGBM/workflow_config_lightgbm_Alpha158.yaml", "LightGBM+Alpha158"),
    "doubleensemble_a158": (
        "DoubleEnsemble/workflow_config_doubleensemble_Alpha158.yaml",
        "DoubleEnsemble+Alpha158",
    ),
    "catboost_a158": ("CatBoost/workflow_config_catboost_Alpha158.yaml", "CatBoost+Alpha158"),
    "xgboost_a158": ("XGBoost/workflow_config_xgboost_Alpha158.yaml", "XGBoost+Alpha158"),
    "linear_a158": ("Linear/workflow_config_linear_Alpha158.yaml", "Linear+Alpha158"),
    # --- 神经网络模型 ---
    "mlp_a158": ("MLP/workflow_config_mlp_Alpha158.yaml", "MLP+Alpha158"),
    "tra_a158": ("TRA/workflow_config_tra_Alpha158.yaml", "TRA+Alpha158"),
    "transformer_a158": (
        "Transformer/workflow_config_transformer_Alpha158.yaml",
        "Transformer+Alpha158",
    ),
    "tcn_a158": ("TCN/workflow_config_tcn_Alpha158.yaml", "TCN+Alpha158"),
    "localformer_a158": (
        "Localformer/workflow_config_localformer_Alpha158.yaml",
        "Localformer+Alpha158",
    ),
    "alstm_a158": ("ALSTM/workflow_config_alstm_Alpha158.yaml", "ALSTM+Alpha158"),
    "gats_a158": ("GATs/workflow_config_gats_Alpha158.yaml", "GATs+Alpha158"),
    "lstm_a158": ("LSTM/workflow_config_lstm_Alpha158.yaml", "LSTM+Alpha158"),
    "gru_a158": ("GRU/workflow_config_gru_Alpha158.yaml", "GRU+Alpha158"),
    "tabnet_a158": ("TabNet/workflow_config_TabNet_Alpha158.yaml", "TabNet+Alpha158"),
    # --- Alpha360 特征集 ---
    "lightgbm_a360": ("LightGBM/workflow_config_lightgbm_Alpha360.yaml", "LightGBM+Alpha360"),
    "doubleensemble_a360": (
        "DoubleEnsemble/workflow_config_doubleensemble_Alpha360.yaml",
        "DoubleEnsemble+Alpha360",
    ),
    "catboost_a360": ("CatBoost/workflow_config_catboost_Alpha360.yaml", "CatBoost+Alpha360"),
    "xgboost_a360": ("XGBoost/workflow_config_xgboost_Alpha360.yaml", "XGBoost+Alpha360"),
    "mlp_a360": ("MLP/workflow_config_mlp_Alpha360.yaml", "MLP+Alpha360"),
}

# 使用 torch 的模型目录 —— 这些模型在 macOS 上需要限制 OpenMP 线程数
TORCH_MODELS = {
    "MLP", "LSTM", "GRU", "TRA", "TCN", "Transformer",
    "Localformer", "GATs", "ALSTM", "TabNet", "TFT", "TCTS",
}

# 官方 README 公布的 CSI300 + Alpha158 结果, 用于横向对照
# (年化收益, 信息比率, 最大回撤)
OFFICIAL = {
    "DoubleEnsemble+Alpha158": (0.1158, 1.3432, -0.0920),
    "LightGBM+Alpha158": (0.0901, 1.0164, -0.1038),
    "MLP+Alpha158": (0.0895, 1.1408, -0.1103),
    "XGBoost+Alpha158": (0.0780, 0.9070, -0.1168),
    "CatBoost+Alpha158": (0.0765, 0.8032, -0.1092),
    "TRA+Alpha158": (0.0718, 1.0835, -0.0760),
    "Linear+Alpha158": (0.0692, 0.9209, -0.1509),
    "GATs+Alpha158": (0.0497, 0.7338, -0.0777),
    "ALSTM+Alpha158": (0.0470, 0.6992, -0.1072),
    "Localformer+Alpha158": (0.0438, 0.6600, -0.0952),
    "LSTM+Alpha158": (0.0381, 0.5561, -0.1207),
    "GRU+Alpha158": (0.0344, 0.5160, -0.1017),
    "Transformer+Alpha158": (0.0273, 0.3970, -0.1101),
    "TCN+Alpha158": (0.0262, 0.4133, -0.1090),
    "TabNet+Alpha158": (0.0227, 0.3676, -0.1089),
}

# 官方 README 公布的 CSI300 + Alpha360 结果
OFFICIAL_360 = {
    "DoubleEnsemble+Alpha360": (0.0462, 0.6151, -0.0915),
    "LightGBM+Alpha360": (0.0558, 0.7632, -0.0659),
    "CatBoost+Alpha360": (0.0292, 0.3781, -0.0862),
    "XGBoost+Alpha360": (0.0344, 0.4527, -0.1004),
    "MLP+Alpha360": (0.0029, 0.0274, -0.1385),
}


def adapt_yaml(
    src_rel: str,
    dst: str,
    market: str = "csi300",
    reduce_epochs: int = 0,
    device: str = "cpu",
    time_split: str = "local",
) -> bool:
    src = os.path.join(GHTEST, src_rel)
    if not os.path.exists(src):
        print(f"  跳过: 官方 YAML 不存在 {src}")
        return False
    cmd = [
        sys.executable,
        os.path.join(PROJECT, "scripts", "adapt_workflow.py"),
        "--src", src,
        "--dst", dst,
        "--market", market,
        "--device", device,
        "--time-split", time_split,
    ]
    if reduce_epochs:
        cmd += ["--reduce-epochs", str(reduce_epochs)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"  适配失败: {res.stderr[-500:]}")
        return False
    return True


def parse_metrics(log_path: str) -> dict:
    """从 qrun 日志里抽 IC 与回测指标."""
    out = {}
    try:
        with open(log_path, errors="ignore") as f:
            text = f.read()
    except OSError:
        return out

    m = re.search(r"\{\'IC\':.*?\}", text, re.S)
    if m:
        for k in ("IC", "ICIR", "Rank IC", "Rank ICIR"):
            mm = re.search(rf"'{re.escape(k)}':\s*np\.float64\(([-\d.e]+)\)", m.group(0))
            if mm:
                out[k] = float(mm.group(1))

    # 三段分析: benchmark / excess without cost / excess with cost
    for label, key in (
        ("The following are analysis results of benchmark return", "bench"),
        ("The following are analysis results of the excess return without cost", "ex_nocost"),
        ("The following are analysis results of the excess return with cost", "ex_cost"),
    ):
        idx = text.find(label)
        if idx < 0:
            continue
        seg = text[idx : idx + 400]
        for metric in ("annualized_return", "information_ratio", "max_drawdown"):
            mm = re.search(rf"{metric}\s+(-?[\d.]+)", seg)
            if mm:
                out[f"{key}_{metric}"] = float(mm.group(1))
    return out


def run_one(
    name: str,
    rel: str,
    label: str,
    provider: str,
    market: str = "csi300",
    reduce_epochs: int = 0,
    device: str = "cpu",
    time_split: str = "local",
) -> dict:
    wf_dir = os.path.join(PROJECT, "配置")
    os.makedirs(wf_dir, exist_ok=True)
    dst = os.path.join(wf_dir, f"{name}.yaml")
    log = os.path.join(PROJECT, "logs", f"run_{name}.log")

    print(f"\n>>> {label}")
    if not adapt_yaml(rel, dst, market, reduce_epochs, device, time_split):
        return {"name": label, "status": "跳过(无官方配置)"}

    env = dict(os.environ)
    env["MLFLOW_ALLOW_FILE_STORE"] = "true"
    # torch 系时序模型在 macOS 上多线程 OpenMP 会直接 SIGSEGV(段错误),
    # 表现为 qrun 进程无日志直接 exit -11; 限制 OpenMP 线程数可规避.
    # Linux + NVIDIA GPU 机器上不存在该问题, 也不需要限制线程数.
    if device == "cpu" and rel.split("/")[0] in TORCH_MODELS:
        env.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    with open(log, "w") as lf:
        res = subprocess.run(
            [os.path.join(PROJECT, ".venv", "bin", "qrun"), dst,
             "--experiment-name", f"bench_{name}"],
            cwd=PROJECT, env=env, stdout=lf, stderr=subprocess.STDOUT,
        )
    elapsed = (time.time() - t0) / 60

    if res.returncode != 0:
        print(f"  失败 (exit {res.returncode}), 用时 {elapsed:.1f} 分钟, 日志: {log}")
        return {"name": label, "status": f"失败({res.returncode})"}

    metrics = parse_metrics(log)
    metrics.update({"name": label, "status": "OK", "minutes": round(elapsed, 1)})
    print(f"  完成, 用时 {elapsed:.1f} 分钟")
    return metrics


def report_only(keys: list) -> int:
    """不重跑, 只从已有日志重新解析指标并汇总(用于汇总多批次的结果)."""
    rows = []
    for k in keys:
        rel, label = MODELS[k]
        log = os.path.join(PROJECT, "logs", f"run_{k}.log")
        if not os.path.exists(log):
            continue
        metrics = parse_metrics(log)
        if not metrics:
            continue
        metrics.update({"name": label, "status": "OK"})
        rows.append(metrics)
    print_table(rows)
    return 0


def print_table(rows: list) -> None:
    ok = [r for r in rows if r.get("status") == "OK"]
    if not ok:
        print("\n没有成功完成的模型")
        return

    ok.sort(key=lambda r: -r.get("ex_cost_annualized_return", -9))
    hdr = f"{'模型':<26}{'年化':>9}{'IR':>8}{'最大回撤':>10}{'IC':>8}{'ICIR':>8}{'官方年化':>10}{'官方IR':>9}"
    print("\n" + "=" * len(hdr))
    print(f"{'模型 (csi300, 2020-01~2026-11)':<26}")
    print("-" * len(hdr))
    for r in ok:
        name = r["name"]
        off = OFFICIAL.get(name) or OFFICIAL_360.get(name)
        off_s = f"{off[0]:>10.2%}" if off else f"{'-':>10}"
        off_ir = f"{off[1]:>9.2f}" if off else f"{'-':>9}"
        print(
            f"{name:<26}"
            f"{r.get('ex_cost_annualized_return', float('nan')):>9.2%}"
            f"{r.get('ex_cost_information_ratio', float('nan')):>8.2f}"
            f"{r.get('ex_cost_max_drawdown', float('nan')):>10.2%}"
            f"{r.get('IC', float('nan')):>8.4f}"
            f"{r.get('ICIR', float('nan')):>8.3f}"
            f"{off_s}"
            f"{off_ir}"
        )
    print("=" * len(hdr))
    print("说明1: '年化/IR/最大回撤' 为含交易成本的超额收益, 按 qlib risk_analysis 默认口径")
    print("       (mode='sum', 净值曲线 = 日收益算术累加) 统计, 与官方 README 同口径")
    print("       若按复利口径(几何净值), 沪深300 同期最大回撤约 -45.6% 而非 -56.0%")
    print("说明2: 官方列为 qlib 官方 README 在 CSI300 + 2008~2020 上的年化收益,")
    print("       本地列为 2020-01~2026-11 且股票池为当前成分股快照, 时段不同仅供量级参照")


def main() -> int:
    ap = argparse.ArgumentParser(description="批量跑 qlib 官方 benchmark")
    ap.add_argument("--models", default="", help="逗号分隔的模型 key, 见脚本内 MODELS")
    ap.add_argument("--all", action="store_true", help="跑全部模型")
    ap.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data_akshare")
    ap.add_argument("--market", default="csi300", help="股票池 csi300/csi500/csi100")
    ap.add_argument(
        "--reduce-epochs",
        type=int,
        default=0,
        help="把 torch 系模型的 n_epochs 压到不超过该值(0 = 不限, 用官方配置)",
    )
    ap.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="cpu: 关 GPU; gpu: 保留官方 GPU 参数(Poisson bootstrap / GPU: 0)",
    )
    ap.add_argument(
        "--ghtest",
        default="",
        help="官方 benchmark 配置目录, 默认读环境变量 QLIB_BENCH_DIR 或 /tmp/ghtest/examples/benchmarks",
    )
    ap.add_argument(
        "--time-split",
        choices=("local", "official"),
        default="local",
        help="local: 映射到本地 akshare 数据区间; official: 保留官方 2008~2020 划分",
    )
    ap.add_argument(
        "--report-only",
        action="store_true",
        help="不跑模型, 只从 logs/ 下已有日志重新汇总出表",
    )
    args = ap.parse_args()

    global GHTEST
    if args.ghtest:
        GHTEST = args.ghtest

    if args.all:
        keys = list(MODELS)
    elif args.models:
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
    else:
        print("请用 --models 指定模型, 或 --all")
        print("可用: " + ", ".join(MODELS))
        return 1

    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        print(f"未知模型: {unknown}")
        return 1

    if args.report_only:
        return report_only(keys)

    rows = []
    for k in keys:
        rel, label = MODELS[k]
        rows.append(
            run_one(
                k,
                rel,
                label,
                args.provider_uri,
                args.market,
                args.reduce_epochs,
                args.device,
                args.time_split,
            )
        )

    print_table(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

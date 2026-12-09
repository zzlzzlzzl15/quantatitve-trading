#!/usr/bin/env python3
"""调仓周期对比: 同一模型在不同 trade_unit 下回测, 对比收益/风险/换手.

背景: 官方 benchmark 固定 trade_unit: 1day(日频调仓). 换策略时调仓周期是
最关键的稳健性检验之一 —— 若某周期只在特定调仓频率下有效, 多半是过拟合.

做法: 复制已适配的 workflow YAML, 只改 strategy.kwargs.trade_unit,
用独立 experiment 名跑 qrun, 结果落在 mlruns/ 下由 analyze_periods.py 汇总.

用法:
    python 脚本/工具/run_freq_compare.py --model lightgbm_a158 --freqs day,5day,week,month
    python 脚本/工具/run_freq_compare.py --model lightgbm_a158 --freqs day,2day,5day,10day,20day,week,month
    python 脚本/工具/run_freq_compare.py --model linear_a158 --freqs day,week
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
sys.path.insert(0, os.path.join(PROJECT, "scripts"))

from quantlab.ml.run_benchmarks import MODELS  # noqa: E402


# qlib 频率名 -> 实验名后缀(用于生成独立 experiment, 便于汇总)
FREQ_TAG = {
    "day": "1d",
    "2day": "2d",
    "5day": "5d",
    "10day": "10d",
    "20day": "20d",
    "week": "week",
    "month": "month",
}


def set_time_per_step(text: str, step: str) -> str:
    """把回测步长改成指定周期, 即调仓频率.

    qlib 的 TopkDropoutStrategy 本身没有 trade_unit 参数, 调仓频率由
    PortAnalysisRecord 的 executor.kwargs.time_per_step 控制:
        port_analysis_config:
            executor:
                class: SimulatorExecutor
                module_path: qlib.backtest.executor
                kwargs:
                    time_per_step: 5day
    该参数同时决定回测产物 report_normal_{n}day.pkl 的采样频率.
    """
    # 已有 executor 块 -> 就地替换 time_per_step
    pat = re.compile(r"^(\s*)time_per_step:\s*\S+", re.M)
    if pat.search(text):
        return pat.sub(lambda m: f"{m.group(1)}time_per_step: {step}", text)

    # 没有 -> 在 port_analysis_config 块内插入 executor
    anchor = re.compile(r"^(port_analysis_config:.*)$", re.M)
    m = anchor.search(text)
    if not m:
        raise SystemExit("YAML 中未找到 port_analysis_config, 无法插入 executor")
    block = (
        "\n    executor:\n"
        "        class: SimulatorExecutor\n"
        "        module_path: qlib.backtest.executor\n"
        "        kwargs:\n"
        f"            time_per_step: {step}\n"
        "            generate_portfolio_metrics: True"
    )
    return text[: m.end()] + block + text[m.end():]


def main() -> int:
    ap = argparse.ArgumentParser(description="调仓周期对比回测")
    ap.add_argument("--model", required=True, help="MODELS 里的 key, 如 lightgbm_a158")
    ap.add_argument(
        "--freqs",
        default="day,5day,week,month",
        help="qlib 回测步长, 逗号分隔. 可用 day/2day/5day/10day/20day/week/month; "
        "注意 2day/10day/20day 需先执行 脚本/工具/patch_qlib_calendar_compat.py "
        "修复 qlib 的日历越界 bug",
    )
    ap.add_argument("--base-yaml", default="", help="已适配的 workflow, 默认取 workflows/<model>.yaml")
    ap.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data_akshare")
    args = ap.parse_args()

    if args.model not in MODELS:
        print(f"未知模型 {args.model}, 可选: {', '.join(MODELS)}")
        return 1

    base = args.base_yaml or os.path.join(PROJECT, "配置", f"{args.model}.yaml")
    if not os.path.exists(base):
        print(f"未找到已适配的 workflow: {base}")
        print("请先跑: python 脚本/工具/run_benchmarks.py --models " + args.model)
        return 1

    with open(base) as f:
        base_text = f.read()

    wf_dir = os.path.join(PROJECT, "配置")
    os.makedirs(wf_dir, exist_ok=True)
    os.makedirs(os.path.join(PROJECT, "logs"), exist_ok=True)

    env = dict(os.environ)
    env["MLFLOW_ALLOW_FILE_STORE"] = "true"

    for freq in [x.strip() for x in args.freqs.split(",") if x.strip()]:
        tag = f"{args.model}_freq{FREQ_TAG.get(freq, freq)}"
        dst = os.path.join(wf_dir, f"{tag}.yaml")
        log = os.path.join(PROJECT, "logs", f"run_{tag}.log")
        with open(dst, "w") as f:
            f.write(set_time_per_step(base_text, freq))
        print(f"\n>>> {MODELS[args.model][1]}  调仓步长 = {freq}")
        t0 = time.time()
        with open(log, "w") as lf:
            res = subprocess.run(
                [
                    os.path.join(PROJECT, ".venv", "bin", "qrun"),
                    dst,
                    "--experiment-name",
                    f"bench_{tag}",
                ],
                cwd=PROJECT,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        elapsed = (time.time() - t0) / 60
        if res.returncode != 0:
            print(f"  失败 (exit {res.returncode}), 用时 {elapsed:.1f} 分钟, 日志: {log}")
        else:
            print(f"  完成, 用时 {elapsed:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

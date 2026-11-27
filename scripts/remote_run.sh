#!/usr/bin/env bash
# 在远程 GPU 机器上一键跑 qlib 官方 benchmark.
#
# 用法:
#   bash scripts/remote_run.sh                 # 用默认(官方 cn_data 数据集 + 官方时间划分)
#   DATA_DIR=~/.qlib/qlib_data/cn_data_akshare \
#   TIME_SPLIT=local bash scripts/remote_run.sh   # 用本机采集的 akshare 数据集
#
# 环境变量:
#   QLIB_REPO     qlib 仓库路径           默认 ~/qlib
#   DATA_DIR      qlib 数据集路径         默认 ~/.qlib/qlib_data/cn_data
#   TIME_SPLIT    local | official        默认 official
#   MODELS        要跑的模型 key 列表      默认跑全部神经网络系
#   BENCH_DIR     官方 benchmark 配置目录   默认 $QLIB_REPO/examples/benchmarks

set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QLIB_REPO="${QLIB_REPO:-$HOME/qlib}"
DATA_DIR="${DATA_DIR:-$HOME/.qlib/qlib_data/cn_data}"
TIME_SPLIT="${TIME_SPLIT:-official}"
BENCH_DIR="${BENCH_DIR:-$QLIB_REPO/examples/benchmarks}"

# 默认跑神经网络系 + MLP(官方表里 IR 最高的一个), 表格系在本机 Mac 上已跑完
DEFAULT_MODELS="mlp_a158,lstm_a158,gru_a158,tcn_a158,transformer_a158,localformer_a158,alstm_a158,gats_a158,tra_a158,tabnet_a158"
MODELS="${MODELS:-$DEFAULT_MODELS}"

echo "=== 环境检查 ==="
echo "项目目录 : $PROJECT"
echo "qlib 仓库: $QLIB_REPO"
echo "数据集   : $DATA_DIR"
echo "时间划分 : $TIME_SPLIT"
echo "待跑模型 : $MODELS"

if [ ! -d "$BENCH_DIR" ]; then
    echo "错误: 找不到官方 benchmark 配置目录 $BENCH_DIR" >&2
    echo "请先执行: git clone --depth 1 https://github.com/microsoft/qlib.git $QLIB_REPO" >&2
    exit 1
fi

if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 找不到数据集 $DATA_DIR" >&2
    echo "请先下载官方数据: cd $QLIB_REPO && python scripts/get_data.py qlib_data \\" >&2
    echo "    --target_dir $DATA_DIR --region cn --version v1" >&2
    exit 1
fi

# 1) torch>=2.7 与 qlib 0.9.7 的兼容补丁(幂等)
echo "=== 打 torch 兼容补丁 ==="
python scripts/patch_qlib_torch_compat.py

# 2) GPU 自检
echo "=== GPU 自检 ==="
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("警告: 没有可用 GPU, torch 模型会退化成 CPU 慢跑")
PY

# 3) 跑
export MLFLOW_ALLOW_FILE_STORE=true
mkdir -p logs

echo "=== 开始跑 ==="
python -u scripts/run_benchmarks.py \
    --models "$MODELS" \
    --device gpu \
    --time-split "$TIME_SPLIT" \
    --provider-uri "$DATA_DIR" \
    --ghtest "$BENCH_DIR" \
    2>&1 | tee logs/bench_gpu.log

echo
echo "=== 完成, 汇总表见上 ==="
echo "结果日志: logs/bench_gpu.log 及 logs/run_*.log"

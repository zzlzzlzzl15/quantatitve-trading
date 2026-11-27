# 远程 GPU 机器运行 qlib 官方 benchmark 指南

本机（MacBook Air，无 NVIDIA 显卡）已完成 **表格系 5 个模型**；神经网络系（torch）
因算力受限，需在另一台 GPU 机器上运行。本文档给出可直接复制执行的完整步骤。

---

## 0. 需要同步到 GPU 机的文件

本项目目录下这些脚本要一并拷过去：

```
scripts/adapt_workflow.py          # 官方 YAML -> 本地数据集/硬件适配
scripts/run_benchmarks.py          # 批量跑 + 汇总对比表
scripts/patch_qlib_torch_compat.py # qlib x torch>=2.7 兼容补丁
```

打包传输：

```bash
# 在本机(Mac)执行
cd ~/Desktop/个人文件夹/量化交易
tar czf quant_scripts.tar.gz scripts/adapt_workflow.py scripts/run_benchmarks.py \
    scripts/patch_qlib_torch_compat.py
scp quant_scripts.tar.gz user@<GPU机器IP>:~/~/   # 改成实际路径
```

---

## 1. GPU 机器环境准备

```bash
# 1.1 克隆官方仓库（benchmark 配置在里面）
git clone --depth 1 https://github.com/microsoft/qlib.git ~/qlib
cd ~/qlib

# 1.2 Python 依赖
pip install pyqlib==0.9.7
pip install catboost xgboost

# 1.3 PyTorch（按实际 CUDA 版本选一条，不要用 pip 默认源装，否则拿到的是 CPU 版）
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA 12.1
# pip install torch --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8
# pip install torch --index-url https://download.pytorch.org/whl/cpu    # 仅 CPU

# 1.4 验证 GPU 可用
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> 若 `torch.cuda.is_available()` 为 `False`，说明装成了 CPU 版，后面所有 torch 模型都会退化成 CPU 慢跑。

---

## 2. 数据准备（二选一）

### 方案 A：官方 cn_data 数据集（推荐，可直接对标官方 README 数字）

官方 README 的性能表就是基于这个数据集跑出来的，用它结果才具备可比性。

```bash
cd ~/qlib
python scripts/get_data.py qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn --version v1
```

> 官方明确说明要用 **v1** 版本：v2 的数据来自 YahooFinance（不稳定），官方自己都提示
> "the results of v2 and v1 may differ"。
> 官方仓库还提供了 `scripts/get_data.py qlib_data --region cn --version v1` 的
> 加速下载方式（国内可配合 `https://github.com/chenditc/investment_data` 镜像）。

### 方案 B：沿用本机采集的 akshare 数据集（2010~2026 真实行情）

本机已用 akshare 采了 2010 年至今的 A 股前复权日线并转成 qlib 二进制格式，
含 csi300 / csi500 / csi100 成分池，共 502 MB：

```bash
# 在本机(Mac)执行
tar czf cn_data_akshare.tar.gz -C ~/.qlib/qlib_data cn_data_akshare
scp cn_data_akshare.tar.gz user@<GPU机器IP>:~/

# 在 GPU 机器执行
mkdir -p ~/.qlib/qlib_data
tar xzf ~/cn_data_akshare.tar.gz -C ~/.qlib/qlib_data
```

此方案下必须用 `--time-split local`（把官方 2008~2020 划分映射到本地 2010~2026 区间），
结果与官方表格**不可直接比较**，只能看模型间相对排序。

---

## 3. 打兼容补丁（重要）

qlib 0.9.7 判断 torch 版本时用了**字符串比较**：

```python
if str(torch.__version__).split("+", maxsplit=1)[0] <= "2.6.0":   # 传 verbose=True
```

torch 2.7 起 `ReduceLROnPlateau.__init__` 移除了 `verbose` 参数。字符串比较下
`"2.15.0" <= "2.6.0"` 为真，于是新版 torch 反而走进旧分支直接报错：

```
TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'
```

补丁把它改成数值比较，**幂等**，可重复执行：

```bash
python scripts/patch_qlib_torch_compat.py
# 输出: .../qlib/contrib/model/pytorch_nn.py: patched
```

---

## 4. 运行

### 4.1 单个模型（GPU 机上直接用官方 YAML，无需适配）

```bash
cd ~/qlib
export MLFLOW_ALLOW_FILE_STORE=true     # mlflow 3.x 对 FileStore 的兼容开关

qrun examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml \
     --experiment-name lightgbm_a158

qrun examples/benchmarks/TRA/workflow_config_tra_Alpha158.yaml \
     --experiment-name tra_a158
```

### 4.2 批量跑 + 自动出对比表（推荐）

```bash
# 把项目目录放到 ~/quant
cd ~/quant
export MLFLOW_ALLOW_FILE_STORE=true
export QLIB_BENCH_DIR=~/qlib/examples/benchmarks      # 官方 benchmark 配置目录

# 方案 A(官方数据): --time-split official --provider-uri ~/.qlib/qlib_data/cn_data
# 方案 B(本地数据): --time-split local    --provider-uri ~/.qlib/qlib_data/cn_data_akshare

python -u scripts/run_benchmarks.py \
  --models mlp_a158,lstm_a158,gru_a158,tcn_a158,transformer_a158,localformer_a158,alstm_a158,gats_a158,tra_a158,tabnet_a158 \
  --device gpu \
  --time-split official \
  --provider-uri ~/.qlib/qlib_data/cn_data \
  --ghtest ~/qlib/examples/benchmarks \
  2>&1 | tee logs/bench_gpu.log
```

参数说明：

| 参数 | 作用 |
|---|---|
| `--device gpu` | 保留官方 GPU 参数（`GPU: 0`、CatBoost `bootstrap_type: Poisson`）；`cpu` 则关闭 GPU 并把 Poisson 换成 CPU 可用的 Bernoulli |
| `--time-split official` | 保留官方 2008~2020 时间划分，配合官方 cn_data 才能复现 README 数字；`local` 则映射到本地 akshare 的 2010~2026 |
| `--reduce-epochs N` | 把 `n_epochs` 压到 ≤N（GPU 机一般不需要，官方配置就是为 GPU 调的） |
| `--report-only` | 不重跑，只从 `logs/` 下已有日志重新汇总出表 |
| `--market csi500` | 换股票池（同时自动把基准切到 SH000905） |

### 4.3 只想跑 1 个 torch 模型

```bash
python -u scripts/run_benchmarks.py --models tra_a158 --device gpu --time-split official \
  --provider-uri ~/.qlib/qlib_data/cn_data --ghtest ~/qlib/examples/benchmarks
```

---

## 5. 结果回收与汇总

跑完后 `logs/bench_gpu.log` 里就有汇总表。把日志拷回本机后，
用本机的脚本重新汇总（同一套 `logs/` 目录即可）：

```bash
# 本机执行
scp user@<GPU机器IP>:~/quant/logs/run_*.log ~/Desktop/个人文件夹/量化交易/logs/
cd ~/Desktop/个人文件夹/量化交易
python -u scripts/run_benchmarks.py --report-only --models mlp_a158,lstm_a158,gru_a158,...
```

---

## 6. 注意事项

1. **口径差异**：qlib 的 `risk_analysis` 默认 `mode="sum"`，净值曲线是**日收益算术累加**，
   不是复利。同一段行情，qlib 口径下沪深300 最大回撤约 -56%，复利口径约 -45.6%。
   官方 README 用的就是 qlib 口径，两者可比。

2. **幸存者偏差**：本项目的 csi300 成分股来自**当前**成分股快照
   （`akshare.index_stock_cons_csindex` 取的是最新名单），回测 2020~2026 时
   用了"事后才知道"的成分股，绝对业绩会偏高。官方数据集的成分池是按历史时点存储的，
   没有这个问题。

3. **回测区间不同**：官方表格是 2017-01~2020-08（测试段），本地是 2020-01~2026-11。
   2020~2026 包含 2021 高点后的深跌与 2024 的反弹，绝对收益天然更高。

4. **mlflow 报错**：`MlflowException: The filesystem tracking backend ... is in maintenance mode`
   —— 设 `MLFLOW_ALLOW_FILE_STORE=true` 即可，已在脚本内自动设置。

5. **macOS 上 torch 系会 SIGSEGV**：本机直接 `qrun` torch 模型会无日志 `exit -11`
   （段错误，OpenMP 多线程冲突）。脚本已自动为 CPU 模式注入 `OMP_NUM_THREADS=1`；
   Linux + NVIDIA GPU 机器上无此问题。

6. **官方 README 的 TRA 有两行**（一行是"selected 20 features"版本，一行是完整 Alpha158），
   `workflow_config_tra_Alpha158.yaml` 对应完整版年化 0.0718。

---

## 7. 可选：官方多次运行取均值

官方 README 的数字是 20 个随机种子跑出来的均值/标准差。若要对齐这个口径，
官方仓库提供了批量脚本：

```bash
cd ~/qlib/examples
python run_all_model.py run 20 tra Alpha158 csi300
python run_all_model.py run 20 lstm Alpha158 csi300
```

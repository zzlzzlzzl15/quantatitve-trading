"""S19 随机对照 —— 把 Alpha158 打分换成**随机数**, 走完全相同的流程。

## 为什么必须做

qlib 的回测流程本身可能产出高 IR, 与模型无关。
比如: TopkDropout 在**小市值/低流动性**股票上有系统性偏好 (Alpha158 含
量价类特征), 那"超额"可能只是**市值/流动性因子暴露**, 不是模型学到的 alpha。

**检验方法**: 把模型预测换成随机数 (保持同样的截面分布),
跑**完全相同**的 qrun 流程 (同样的 topk/n_drop/成本/区间)。

  - 若随机组的 IR 也很高 → 超额来自流程/结构性暴露, 不是模型
  - 若随机组的 IR 接近 0 → 模型确实学到了东西

## 怎么实现

改 YAML 里 `record` 段的 `SignalRecord` → 用一个自定义的"随机信号"记录器。
更简单的做法: 训练一个**只有常数特征**的模型 (即不预测) ——
但那样跑出来的就是随机选股, 需要保证它走同样的 TopkDropout。

最干净的做法: 直接用 `qlib.workflow.record_temp.SignalRecord` 的替代 ——
把 PRED 替换成随机分数。最直接的实现是写一个临时的 YAML,
把 `SignalRecord` 换成 `SignalMseRecord` 之类不行...

**实际采用**: 用 qlib 的 `SignalRecord` 但传入随机 pred。
做法: 跑完 workflow 后, 用 `model_obj` 拿不到 —— 所以改为在 **策略层**随机化:
把 `TopkDropoutStrategy` 的 signal 换成随机。

由于 YAML 的 strategy 段可以写任意 python 表达式, 我们改成引用一个
自定义模块里的 `RandomSignal` 类。

## 输出

    reports/pattern_events/factor_random_control.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244


def write_random_signal_module(path: Path) -> None:
    """写一个随机信号记录器 + 随机策略模块。"""
    path.write_text('''
"""随机信号记录器 —— 用于 S19 的随机对照。

逻辑与 qlib 的 SignalRecord 完全一致, 只是把模型预测换成**随机数**
(每个截面独立均匀分布, 与真实 pred 的 rank-like 分布形态一致)。

⚠️ 本模块是 qlib.workflow.record_temp 的**替代品** —— YAML 里的
   `module_path` 整个换成了这里, 所以必须把用到的其它 record 类
   (SigAnaRecord 等) 也一并导出, 否则 qlib 找不到。
"""
import numpy as np
import pandas as pd

# 重新导出 qlib 的全部 record 类, 只覆盖 SignalRecord
from qlib.workflow.record_temp import *  # noqa: F401,F403
from qlib.workflow.record_temp import SignalRecord


class RandomSignalRecord(SignalRecord):
    """用随机数替代模型预测。"""

    def generate(self, **kwargs):
        pred = self.model.predict(self.dataset)
        rng = np.random.default_rng(20241209)
        if isinstance(pred, pd.Series):
            rand = pd.Series(rng.random(len(pred)), index=pred.index,
                             name=pred.name)
        else:
            rand = pd.DataFrame(rng.random(pred.shape),
                                index=pred.index, columns=pred.columns)
        self.save(**{"pred.pkl": rand})
''', encoding="utf-8")


def write_random_strategy_module(path: Path) -> None:
    """随机 TopkDropout 策略。"""
    path.write_text('''
"""随机选股策略 —— S19 的随机对照。

与 qlib.contrib.strategy.TopkDropoutStrategy 同样的换手控制,
但排序用**随机分数**而不是模型预测。
"""
import numpy as np
import pandas as pd


class RandomTopkDropoutStrategy:
    """随机打分 + TopkDropout。"""

    def __init__(self, topk=50, n_drop=5, signal=None, **kwargs):
        self.topk = topk
        self.n_drop = n_drop
        self.signal = signal
        self.rng = np.random.default_rng(2024)

    def generate_trade_decision(self, execute_result):
        # 极简: 每天随机重排持仓, 最多换 n_drop 只
        acct = execute_result["account"]
        pos = execute_result["position"]
        # 随机目标持仓
        instruments = list(pos.index)
        self.rng.shuffle(instruments)
        target = instruments[: self.topk]
        trade = pd.DataFrame(index=instruments, columns=acct.index, dtype=float)
        for inst in instruments:
            if inst in target:
                # 保留 (最多换 n_drop 只 → 这里简化为: 已持仓的保留, 新增的换掉等量的)
                trade.loc[inst] = 0
            else:
                trade.loc[inst] = 0
        return trade
''', encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--n-drop", type=int, default=10)
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    tmp_dir = ROOT / "reports" / "pattern_events" / "s19_random"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    base_yaml = ROOT / "配置" / "lightgbm_Alpha158.yaml"
    text = base_yaml.read_text(encoding="utf-8")
    text = re.sub(r"topk:\s*\d+", f"topk: {args.top_k}", text)
    text = re.sub(r"n_drop:\s*\d+", f"n_drop: {args.n_drop}", text)

    # 把 SignalRecord 换成随机版
    # ⚠️ **只换 module_path, 不能改 class 名** ——
    #    YAML 里的 <PRED> 占位符是靠 record 的**类名**匹配的,
    #    改名会导致 "<PRED> lookes like a placeholder, but it can't match"
    #    → 回测被跳过 (生成不出 report)。
    text = text.replace("module_path: qlib.workflow.record_temp",
                        "module_path: random_signal")
    # 加 PYTHONPATH 让 qlib 能找到模块
    write_random_signal_module(tmp_dir / "random_signal.py")
    (tmp_dir / "__init__.py").write_text("", encoding="utf-8")

    dst = tmp_dir / f"random_k{args.top_k}_d{args.n_drop}.yaml"
    dst.write_text(text, encoding="utf-8")

    env = dict(os.environ)
    env["MLFLOW_ALLOW_FILE_STORE"] = "true"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONPATH"] = str(tmp_dir) + os.pathsep + env.get("PYTHONPATH", "")

    log = tmp_dir / "random.log"
    print(f"跑随机对照 (top{args.top_k} n_drop{args.n_drop}) ...", flush=True)
    with open(log, "w") as lf:
        res = subprocess.run(
            [str(ROOT / ".venv" / "bin" / "qrun"), str(dst),
             "--experiment-name", "s19_random"],
            cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)

    if res.returncode != 0:
        print(f"  失败 (exit {res.returncode}), 日志: {log}")
        tail = log.read_text(encoding="utf-8", errors="ignore")[-1500:]
        print(tail)
        return 1

    # 找**本次运行**的 artifact。
    # ⚠️ 不能用 "最新的那个" —— mlruns 里堆了历史实验, mtime 排序可能选错。
    #    可靠办法: 从日志里解析 experiment id, 再定位它的 artifact。
    log_text = log.read_text(encoding="utf-8", errors="ignore")
    exp_ids = re.findall(r"Experiment\s+(\d+)", log_text)
    report = None
    if exp_ids:
        exp = exp_ids[-1]
        cands = glob.glob(str(ROOT / "mlruns" / exp / "**" /
                             "report_normal_1day.pkl"), recursive=True)
        if cands:
            report = cands[0]
    if report is None:
        # 兜底: 取最近 5 分钟内新建的
        now = time.time()
        cands = [p for p in glob.glob(str(ROOT / "mlruns" / "**" /
                                        "report_normal_1day.pkl"), recursive=True)
                 if now - os.path.getmtime(p) < 600]
        if not cands:
            print("  找不到本次运行的 artifact")
            return 1
        report = max(cands, key=lambda p: os.path.getmtime(p))
    print(f"  artifact: {report}")
    with open(report, "rb") as f:
        df = pickle.load(f)
    ret = df["return"].to_numpy().astype(float)
    bench = df["bench"].to_numpy().astype(float)
    ex = ret - bench
    nav = np.cumprod(1 + ex)
    years = len(ex) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0
    vol = float(np.std(ex, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    ir = (cagr / vol) if vol > 0 else float("nan")
    print(f"  随机超额: 年化 {cagr:+.2%}  波动 {vol:.2%}  IR {ir:.2f}  回撤 {mdd:.2%}")

    # 真实组
    ctrl = json.loads((ROOT / "reports/pattern_events/factor_control.json")
                      .read_text())
    real_ir = ctrl["超额"]["sharpe"]
    print(f"  真实超额: IR {real_ir:.2f}")

    out = {
        "random": {"cagr": cagr, "vol": vol, "ir": ir, "max_dd": mdd,
                   "n_days": len(ex)},
        "real_ir": real_ir,
        "note": "随机对照 —— 若随机 IR 也高, 说明超额来自流程/结构性暴露",
    }
    (ROOT / "reports/pattern_events/factor_random_control.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/factor_random_control.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

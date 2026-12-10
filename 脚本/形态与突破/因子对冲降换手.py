"""S19 —— qlib 因子增强 + 指数对冲 + 降换手 (用 qrun 跑工作流)。

> 2026-12-09 ｜ 对应总策略表 S19。

## 背景

qlib Alpha158 的审计结论 (BACKTEST_AUDIT.md):
    真实 alpha: 年化超额 **+17.76%** (从 +33.21% 打折后)
    但**年换手 51 倍** → 年成本 ≈ 51 × 0.13% ≈ **6.6%**
    股票池只有 50 只 (TopkDropout)

**这是本仓股票层除 S15 外唯一被确认有 alpha 的东西。**
S19 要解决: 怎么把它变成**可用**的收益源。

## 三件事

  1. **降换手**: TopkDropout 的 n_drop 越大换手越低 (0=全换, 越大越少换)
  2. **更多股票**: topk 50 → 100/200, 降低集中度
  3. **指数对冲**: 用 IF/IC 对冲 beta → 组合只剩 alpha, 波动大降

## 怎么跑

复用本仓已验证的 `qrun` 模式 (脚本/机器学习/run_benchmarks.py):
  1. 生成临时 YAML (改 topk / n_drop / 回测区间)
  2. `qrun` 执行 → 日志里有 IC / 年化 / 回撤 / 换手
  3. 解析日志 → 汇总

对冲的收益用**组合净值序列**算 (从回测结果里取 daily return),
而不是近似 —— 所以要在 YAML 里开 `account` 与 `report` 的 daily 序列。

## 输出

    reports/pattern_events/factor_hedged.json
    reports/pattern_events/factor_hedged_daily.csv   (用于对冲测算)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244
FEE = 0.0013


def run_qrun(base_yaml: Path, top_k: int, n_drop: int, start: str,
             end: str, tmp_dir: Path, tag: str) -> dict:
    """改 YAML 的 topk/n_drop 后跑 qrun, 返回解析出的指标。"""
    text = base_yaml.read_text(encoding="utf-8")
    text = re.sub(r"topk:\s*\d+", f"topk: {top_k}", text)
    text = re.sub(r"n_drop:\s*\d+", f"n_drop: {n_drop}", text)
    # ⚠️ 只改 **回测段** 的起止 (第 21-22 行), 不能动 handler 的
    #    start_time/fit_start_time/fit_end_time —— 那是**训练窗口**,
    #    改了会让训练集为空 (Empty data from dataset)。
    lines = text.split("\n")
    in_bt = False
    for i, ln in enumerate(lines):
        if "backtest:" in ln:
            in_bt = True
            continue
        if in_bt:
            if re.match(r"^\s*start_time:", ln):
                lines[i] = re.sub(r"start_time:\s*\S+", f"start_time: {start}", ln)
            elif re.match(r"^\s*end_time:", ln):
                lines[i] = re.sub(r"end_time:\s*\S+", f"end_time: {end}", ln)
            elif ln.strip() and not ln.startswith((" ", "\t")):
                break
    text = "\n".join(lines)

    dst = tmp_dir / f"{tag}.yaml"
    dst.write_text(text, encoding="utf-8")

    env = dict(os.environ)
    env["MLFLOW_ALLOW_FILE_STORE"] = "true"
    env.setdefault("OMP_NUM_THREADS", "4")
    log = tmp_dir / f"{tag}.log"
    t0 = time.time()
    with open(log, "w") as lf:
        res = subprocess.run(
            [str(ROOT / ".venv" / "bin" / "qrun"), str(dst),
             "--experiment-name", f"s19_{tag}"],
            cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = (time.time() - t0) / 60
    out = {"tag": tag, "top_k": top_k, "n_drop": n_drop,
           "returncode": res.returncode, "minutes": round(elapsed, 1),
           "log": str(log)}
    if res.returncode != 0:
        return out
    m = parse_log(log)
    out.update(m)
    return out


def parse_log(log: Path) -> dict:
    """从 qrun 日志里抽关键指标。

    日志结构 (qlib 的 port_analysis):
        'The following are analysis results of benchmark return(1day).'
            annualized_return / information_ratio / max_drawdown
        '... excess return without cost(1day).'
        '... excess return with cost(1day).'      ← **这个才是我们要的**

    策略的真实表现 = excess return with cost (已扣交易成本, 相对基准的超额)。
    """
    text = log.read_text(encoding="utf-8", errors="ignore")
    out = {}

    # IC
    for key, pat in (("IC", r"'IC':\s*np\.float64\(([\-\d.eE]+)\)"),
                      ("ICIR", r"'ICIR':\s*np\.float64\(([\-\d.eE]+)\)")):
        m = re.search(pat, text)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass

    # 分段抓: benchmark / excess without cost / excess with cost
    blocks = {}
    for label, marker in (
        ("基准", "analysis results of benchmark return"),
        ("超额_未扣成本", "analysis results of the excess return without cost"),
        ("超额_含成本", "analysis results of the excess return with cost"),
    ):
        i = text.find(marker)
        if i < 0:
            continue
        seg = text[i:i + 600]
        blk = {}
        for k, p in (("年化收益", r"annualized_return\s+([\-\d.]+)"),
                     ("信息比率", r"information_ratio\s+([\-\d.]+)"),
                     ("最大回撤", r"max_drawdown\s+([\-\d.]+)"),
                     ("日均", r"mean\s+([\-\d.]+)"),
                     ("日波动", r"std\s+([\-\d.]+)")):
            m = re.search(p, seg)
            if m:
                try:
                    blk[k] = float(m.group(1))
                except ValueError:
                    pass
        blocks[label] = blk

    out["blocks"] = blocks
    if "超额_含成本" in blocks:
        b = blocks["超额_含成本"]
        out["年化收益"] = b.get("年化收益")
        out["信息比率"] = b.get("信息比率")
        out["最大回撤"] = b.get("最大回撤")
        out["日均"] = b.get("日均")
        out["日波动"] = b.get("日波动")
    return out


def load_pickle_record(tag: str) -> dict:
    """从 mlflow 里取 port_analysis 的 pkl (含逐日序列, 用于对冲测算)。"""
    import pickle
    import glob
    base = ROOT / "mlruns"
    # 找最近一次该 experiment 的 artifact
    pats = glob.glob(str(base / "**" / f"port_analysis_1day.pkl"), recursive=True)
    if not pats:
        return {}
    newest = max(pats, key=lambda p: Path(p).stat().st_mtime)
    try:
        with open(newest, "rb") as f:
            obj = pickle.load(f)
    except Exception:  # noqa: BLE001
        return {}
    return {"path": newest, "obj": obj}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lightgbm_Alpha158")
    ap.add_argument("--start", default="2020-01-02")
    ap.add_argument("--end", default="2026-11-17")
    ap.add_argument("--configs", default="50:5,50:15,50:25,100:10,100:30,200:20")
    args = ap.parse_args()

    base_yaml = ROOT / "配置" / f"{args.model}.yaml"
    if not base_yaml.exists():
        base_yaml = ROOT / "配置" / f"{args.model.lower()}.yaml"
    print(f"基准 YAML: {base_yaml}")

    tmp_dir = ROOT / "reports" / "pattern_events" / "s19_runs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    configs = []
    for c in args.configs.split(","):
        k, d = c.split(":")
        configs.append((int(k), int(d)))

    results = []
    print(f"\n{'配置':<24} {'年化':>9} {'回撤':>9} {'IR':>7} {'换手':>8} {'耗时':>7}")
    for top_k, n_drop in configs:
        tag = f"{args.model}_k{top_k}_d{n_drop}"
        r = run_qrun(base_yaml, top_k, n_drop, args.start, args.end,
                     tmp_dir, tag)
        results.append(r)
        if r.get("returncode") != 0:
            print(f"  top{top_k} n_drop{n_drop:<3}  失败 (exit {r['returncode']})")
            continue
        print(f"  top{top_k} n_drop{n_drop:<3} {r.get('年化收益', float('nan')):>8.2%} "
              f"{r.get('最大回撤', float('nan')):>8.2%} "
              f"{r.get('信息比率', float('nan')):>7.2f} "
              f"{r.get('IC', float('nan')):>7.4f} {r['minutes']:>6.1f}分")

    out = {"model": args.model, "period": f"{args.start} ~ {args.end}",
           "results": results}
    (ROOT / "reports/pattern_events/factor_hedged.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/factor_hedged.json")
    print(f"日志在 {tmp_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

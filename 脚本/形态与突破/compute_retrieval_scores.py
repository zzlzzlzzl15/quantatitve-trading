"""给事件集算点时检索条件均值 (ret_score), 落盘供**人工复核**使用。

## 这个东西是干什么的

外部方法论里「检索层」的想法是: 看到一个新形态时, 找出历史上**形态 + 上下文**
都相似的片段, 给出它们后续的收益分布 —— 作为**人工复核依据**。

本仓库的 POC (脚本/形态与突破/retrieval_poc.py) 已经证明: 这个分数在**方向上
不可用** (合并 OOS IC = -0.005, 日频 top-20 与随机零假设 p=0.48), 所以它
**不进交易路径**。

但作为**证据展示**它仍然有用: 交易员看到某个形态时, 可以查「历史上类似的情形
后来都怎么走了」。本脚本就是把这份证据算出来落盘。

## 点时保证

- 描述子窗口只到突破日收盘 (形态形成日 → 突破日);
- 邻域标签必须**已经走完** (ready_date ≤ query_date) 才可作为邻居;
- 收缩先验用**同组**的点时历史均值。

用法:
    .venv/bin/python 脚本/形态与突破/compute_retrieval_scores.py
    .venv/bin/python 脚本/形态与突破/compute_retrieval_scores.py --mode global --k 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.retrieval import build_event_panel, retrieval_scores  # noqa: E402

V2_DIR = ROOT / "reports" / "pattern_events" / "v2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(V2_DIR / "sector_breakouts.parquet"))
    ap.add_argument("--out", default=str(V2_DIR / "retrieval_scores.parquet"))
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--mode", default="bucket", choices=["global", "bucket", "regime"])
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--ctx-weight", type=float, default=1.0)
    ap.add_argument("--shrink", type=float, default=20.0)
    args = ap.parse_args()

    print(f"构建事件面板 (H={args.horizon}) ...", flush=True)
    panel = build_event_panel(horizon=args.horizon, events_path=Path(args.events))
    print(f"  事件 {panel.height} 条", flush=True)

    print(f"点时 kNN (mode={args.mode}, k={args.k}) ...", flush=True)
    scored = retrieval_scores(panel, mode=args.mode, k=args.k,
                              ctx_weight=args.ctx_weight, shrink=args.shrink)

    out = scored.select([
        "symbol", "pattern", "direction", "scale", "breakout_date", "formed_date",
        "ret_score", "ret_raw", "ret_n", "ret_prior", "ex",
    ])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path)

    n_ok = int(out["ret_score"].is_not_null().sum())
    print(f"\n已保存 {out_path}")
    print(f"  有检索分数的事件 {n_ok} / {out.height}")
    print(f"  邻居数中位 {out['ret_n'].median()}, 均值 {out['ret_n'].mean():.1f}")
    print("  ⚠️ 该分数已证**方向上不可用** (见 docs/PATTERN_V2_METHODOLOGY.md §四), "
          "仅供人工复核, 不进任何交易路径。")


if __name__ == "__main__":
    main()

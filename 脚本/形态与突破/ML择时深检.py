"""S34 深检 —— ML 择时到底有没有预测力?

> 2026-12-14 ｜ 承接 `ML择时.py`。

## 先纠正一个判定缺陷

`ML择时.py` 里"随机对照 100% 分位"是**误导性**的。

随机对照的基准是"**随机 50% 仓位**", 而随机减仓会**均匀压低夏普**
(随机仓位夏普: 均值 0.296, P95 0.662)。

→ "100% 分位"只说明"ML择时**比随机减仓好**", **不代表"比不择时好"**。

**正确的判定基准是"纯股票腿"**:
    纯股票腿 夏普 0.443
    ML择时   夏普 0.34  ← 仍然更差 ❌

## 本脚本测三件事

    ① **IC (信息系数)**: ML 预测值 与 未来收益 的秩相关。
       这是择时模型的**根本判据** —— 没有 IC, 就不可能有正 alpha。
    ② **IC 的年度一致性**: IC 逐年是否稳定 (择时最忌讳逐年翻转)
    ③ **与传统因子的对比**: 简单均线因子的 IC 是多少?
       → 如果 ML 连一个简单因子都不如, 说明这个任务本身就没信号

## 输出

    reports/pattern_events/ml_timing_ic.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from ML择时 import (  # noqa: E402
    build_features, load_hs300, make_target, walk_forward_ml,
)

OUT = ROOT / "reports/pattern_events/ml_timing_ic.json"


def rank_ic(pred: pd.Series, fwd: pd.Series) -> tuple[float, int]:
    """秩相关 (Spearman) + 样本数。"""
    df = pd.DataFrame({"p": pred, "f": fwd}).dropna()
    if len(df) < 30:
        return float("nan"), len(df)
    if df["p"].nunique() < 2 or df["f"].nunique() < 2:
        return float("nan"), len(df)
    ic = float(df["p"].corr(df["f"], method="spearman"))
    t = ic * np.sqrt(max(len(df) - 2, 1)) / np.sqrt(max(1 - ic ** 2, 1e-9))
    return ic, int(len(df))


def main() -> int:
    print("=" * 96)
    print("S34 深检 —— ML 择时到底有没有预测力 (IC 检验)")
    print("=" * 96)

    idx = load_hs300()
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    px = obj["wide"]["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    idx_a = idx.reindex(px.index).ffill()
    X = build_features(idx_a)
    years = sorted(set(px.index.year))

    print("\n=== ① ML 预测值的 IC (严格 walk-forward OOS) ===")
    print(f"{'horizon':>8} {'IC(全样本)':>11} {'t':>8} {'n':>7} {'IC>0的年份':>11}")
    out = {"ml": {}, "rule": {}}

    for horizon in (5, 10, 20):
        y = idx_a.shift(-horizon) / idx_a - 1.0
        oos = walk_forward_ml(X, y, years, train_years=3, horizon=horizon)
        ic, n = rank_ic(oos, y)
        t = (ic * np.sqrt(max(n - 2, 1)) / np.sqrt(max(1 - ic ** 2, 1e-9))
             if np.isfinite(ic) else float("nan"))
        yearly = {}
        for yr in years:
            m = (oos.index.year == yr)
            if m.sum() < 30:
                continue
            ic_y, n_y = rank_ic(oos[m], y[m])
            if np.isfinite(ic_y):
                yearly[yr] = ic_y
        pos = sum(1 for v in yearly.values() if v > 0)
        print(f"{horizon:>7}日 {ic:>+11.4f} {t:>+8.2f} {n:>7} "
              f"{pos:>6}/{len(yearly)}")
        out["ml"][f"h{horizon}"] = {"ic": ic, "t": t, "n": n,
                                   "yearly": {str(k): v for k, v in yearly.items()}}

    print("\n=== ② 传统因子 (固定规则) 的 IC —— 对照 ===")
    print(f"{'因子':<22} {'horizon':>8} {'IC':>9} {'t':>8} {'n':>7} {'IC>0年份':>10}")
    rules = {
        "250日均线状态": (idx_a > idx_a.rolling(250, min_periods=125).mean()).astype(float),
        "120日均线状态": (idx_a > idx_a.rolling(120, min_periods=60).mean()).astype(float),
        "60日动量": idx_a / idx_a.shift(60) - 1.0,
        "20日反转": -(idx_a / idx_a.shift(20) - 1.0),
        "250日位置分位": ((idx_a - idx_a.rolling(250, min_periods=125).min())
                     / (idx_a.rolling(250, min_periods=125).max()
                        - idx_a.rolling(250, min_periods=125).min())),
    }
    for rname, rser in rules.items():
        for horizon in (10, 20):
            y = idx_a.shift(-horizon) / idx_a - 1.0
            ic, n = rank_ic(rser, y)
            t = (ic * np.sqrt(max(n - 2, 1)) / np.sqrt(max(1 - ic ** 2, 1e-9))
                 if np.isfinite(ic) else float("nan"))
            yearly = {}
            for yr in years:
                m = (rser.index.year == yr)
                if m.sum() < 30:
                    continue
                ic_y, _ = rank_ic(rser[m], y[m])
                if np.isfinite(ic_y):
                    yearly[yr] = ic_y
            pos = sum(1 for v in yearly.values() if v > 0)
            print(f"{rname:<22} {horizon:>7}日 {ic:>+9.4f} {t:>+8.2f} {n:>7} "
                  f"{pos:>7}/{len(yearly)}")
            out["rule"][f"{rname}_h{horizon}"] = {
                "ic": ic, "t": t, "n": n,
                "yearly": {str(k): v for k, v in yearly.items()}}

    print("\n=== ③ 结论 ===")
    best_ml = max(out["ml"].items(), key=lambda kv: kv[1]["ic"])
    best_rule = max(out["rule"].items(), key=lambda kv: kv[1]["ic"])
    print(f"  ML 最好: {best_ml[0]}  IC {best_ml[1]['ic']:+.4f} "
          f"(t={best_ml[1]['t']:+.2f})")
    print(f"  规则最好: {best_rule[0]}  IC {best_rule[1]['ic']:+.4f} "
          f"(t={best_rule[1]['t']:+.2f})")
    if best_rule[1]["ic"] > best_ml[1]["ic"]:
        print("  → **ML 连最简单的规则都不如** —— 说明这个预测任务本身就没信号")
    else:
        print("  → ML 优于规则, 但需看显著性")

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

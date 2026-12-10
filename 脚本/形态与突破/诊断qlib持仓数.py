#!/usr/bin/env python3
"""诊断 qlib 组合的实际持仓数 (不启动 qlib 进程, 只读 artifact)。

## 要查什么

S19 的随机对照 (打分换成随机数) 跑出 年化 +31.60% / IR 3.80,
比真实模型还高。而 YAML 里写的是 `topk: 100` —— 但实际持仓只有 **12 只**。

12 只意味着: 这个"组合"极度集中, 而随机选股能拿到 31% 年化,
说明**收益来自集中持仓的少数几只股票**, 不是选股能力。

## 为什么持仓只有 12 只

qlib 的 `csi300` 成分是**按日期取的**, 但本仓的 qlib 面板里
`csi300` 只有 300 只且很多在某些日期没有数据。
TopkDropout 的 `method_buy=top` 会买 `n_drop + topk - len(last)` 只,
但**买不到就是买不到** —— 实际持仓数 = 当日**可交易**的股票数上限。

所以真实持仓 12 只, 意味着当天只有 12 只股票通过了 `is_stock_tradable`
(有价格、非停牌、未涨跌停)。

→ 组合是个**12 只股票的极度集中组合**, 随机选股能赚 31% 说明
  这 12 只里恰好有几只超级大牛 (招商银行、中远海控、宁德时代…)。

## 输出

    打印随机组与真实组的持仓数分布 + 重合度
"""
from __future__ import annotations

import glob
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def load_run(report_path: str) -> dict:
    base = os.path.dirname(report_path)
    pos_pkl = os.path.join(base, "positions_normal_1day.pkl")
    rep_pkl = report_path
    out = {}
    if os.path.exists(pos_pkl):
        with open(pos_pkl, "rb") as f:
            pos = pickle.load(f)
        counts = []
        names_by_date = {}
        for d, p in pos.items():
            lst = list(p.get_stock_list())
            counts.append(len(lst))
            names_by_date[d] = set(lst)
        out["counts"] = counts
        out["names_by_date"] = names_by_date
    with open(rep_pkl, "rb") as f:
        rep = pickle.load(f)
    out["rep"] = rep
    return out


def main() -> int:
    pats = sorted(glob.glob(str(ROOT / "mlruns" / "**" / "report_normal_1day.pkl"),
                            recursive=True),
                  key=lambda p: os.path.getmtime(p))
    if len(pats) < 2:
        print("artifact 不足")
        return 1
    runs = {"随机(最新)": load_run(pats[-1]),
            "真实(前一个)": load_run(pats[-2])}

    print("=" * 88)
    print("qlib 组合实际持仓数诊断")
    print("=" * 88)
    for nm, r in runs.items():
        c = r.get("counts")
        if not c:
            print(f"{nm}: 无 positions artifact")
            continue
        c = np.array(c)
        print(f"\n{nm}:")
        print(f"  持仓数 中位 {int(np.median(c))}  均值 {c.mean():.1f}  "
              f"最小 {c.min()}  最大 {c.max()}")
        # 持仓数的分布
        vals, cnts = np.unique(c, return_counts=True)
        print("  分布: " + "  ".join(f"{v}只×{n}" for v, n in
                                     sorted(zip(vals, cnts), key=lambda x: -x[1])[:6]))

    # 两个组合的重合度 —— 如果重合度高, 说明"随机"其实保留了同样的持仓
    a = runs["随机(最新)"].get("names_by_date")
    b = runs["真实(前一个)"].get("names_by_date")
    if a and b:
        common = sorted(set(a) & set(b))
        if common:
            jac = []
            for d in common:
                sa, sb = a[d], b[d]
                jac.append(len(sa & sb) / max(len(sa | sb), 1))
            print(f"\n两个组合的重合度: 平均 Jaccard {np.mean(jac):.3f}  "
                  f"(共 {len(common)} 个同日)")
            print("  → 重合度高 = 随机信号下仍在持有同一批股票 "
                  "(TopkDropout 的换手控制把随机性抹掉了)")

    # 随机组的持仓集中度: 各只股票被持有的天数
    a = runs["随机(最新)"].get("names_by_date")
    if a:
        from collections import Counter
        cnt = Counter()
        for d, s in a.items():
            cnt.update(s)
        print(f"\n随机组: 出现过的股票 {len(cnt)} 只, 持有天数最多的 12 只:")
        for sym, n in cnt.most_common(12):
            print(f"    {sym:<10} 持有 {n} 天 ({n/len(a):.0%})")
        top12 = sum(n for _, n in cnt.most_common(12))
        tot = sum(cnt.values())
        print(f"  → 前 12 只占总持仓天数的 {top12/tot:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

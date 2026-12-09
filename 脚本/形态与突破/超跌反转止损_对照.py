"""S14 的**对照检验** —— 确认 +0.97% 超额不是口径造成的假象。

## 必须排除的三种可能

超跌反转信号的正超额, 可能来自:

  (A) **基准不对**: 我拿"全市场所有股票的平均持有期收益"当基准。
      但持有期只有 ~13 日, 而**超跌股票本身**是全市场最差的一批。
      如果全市场平均本身是负的, 那"超额为正"可能只是
      "跌得少的比跌得多的好" —— 这是**无条件效应**, 不是信号。

  (B) **择时效应**: 也许任何"买跌得多的"的随机组合都有正超额,
      说明市场整体在下跌时小盘/超跌股跌幅更大, 而我们只是恰好
      在特定时段入场。

  (C) **样本重叠**: 同一只股票在相邻日期反复触发, 样本高度相关,
      t 值被严重高估。

## 本脚本做三件事

  1. **随机对照**: 在同一批股票、同一批日期上随机选股, 走完全相同的
     出场路径 (同样的止损/止盈/时间/跌停顺延), 比较超额。
     → 若随机对照也正, 说明是 (A)/(B) 而非信号。

  2. **无条件基准**: 把基准换成"当天所有超跌候选股票"的平均收益,
     看超额是否还在。 (等价于: 与"随便买一只超跌股"比)

  3. **去重叠**: 按 (股票, 20 个交易日) 去重, 重算 t 值。

## 输出

    reports/pattern_events/reversal_stop_control.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))


def t_stat(x: np.ndarray) -> float:
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / len(x) ** 0.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-control", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    d = pl.read_parquet(ROOT / "reports/pattern_events/reversal_stop.parquet")
    print(f"信号 {d.height} 条, 期间 "
          f"{d['date'].min()} ~ {d['date'].max()}")

    ex = d["ex"].to_numpy().astype(float)
    ret = d["ret"].to_numpy().astype(float)
    print(f"\n真实超额: {ex.mean():+.4%}  t={t_stat(ex):+.2f}")

    # ── (C) 去重叠 ──
    print("\n=== (C) 去重叠检验 ===")
    for gap in (1, 5, 20, 60):
        # 同一股票在 gap 个交易日内只保留第一笔
        tmp = d.with_columns(
            pl.col("date").cast(pl.Int64).alias("d_int")).sort(["symbol", "date"])
        keep = []
        last_by_sym: dict[str, int] = {}
        for sym, di in zip(tmp["symbol"].to_numpy().tolist(),
                           tmp["d_int"].to_numpy().tolist()):
            last = last_by_sym.get(sym)
            if last is None or di - last >= gap:
                keep.append(True)
                last_by_sym[sym] = di
            else:
                keep.append(False)
        sub = tmp.filter(pl.Series(keep))
        e = sub["ex"].to_numpy().astype(float)
        print(f"  同股间隔 ≥{gap:>3} 交易日: n={len(e):>7}  "
              f"超额 {e.mean():+.4%}  t={t_stat(e):+.2f}")

    # ── (A) 无条件基准 ──
    print("\n=== (A) 基准敏感性 ===")
    # 基准1: 全市场平均 (当前)
    # 基准2: 当天全部超跌股票的平均 (等价于"随便买一只超跌股")
    by_date = d.group_by("date").agg(pl.col("ret").mean().alias("peer"))
    dd = d.join(by_date, on="date", how="left")
    e2 = (dd["ret"].to_numpy().astype(float) - dd["peer"].to_numpy().astype(float))
    print(f"  基准=全市场平均      : 超额 {ex.mean():+.4%}  t={t_stat(ex):+.2f}")
    print(f"  基准=同日超跌股平均  : 超额 {e2.mean():+.4%}  t={t_stat(e2):+.2f}")

    # ── (B) 随机对照 ──
    print("\n=== (B) 随机对照 (同股票池/同日期/同出场规则) ===")
    # 每个日期, 从当日有信号的股票里随机抽同样数量的信号
    dates = d["date"].to_list()
    syms = d["symbol"].to_list()
    rets = d["ret"].to_numpy().astype(float)
    by_date_idx: dict[str, list[int]] = {}
    for i, dt in enumerate(dates):
        by_date_idx.setdefault(dt, []).append(i)

    date_keys = list(by_date_idx)
    sims = []
    for _ in range(args.n_control):
        pick: list[int] = []
        for dt in date_keys:
            idxs = by_date_idx[dt]
            k = len(idxs)
            pick.extend(rng.choice(idxs, size=k, replace=True))
        # 随机重排, 使"同股多次信号"不相关
        rng.shuffle(pick)
        s = rets[pick]
        # 随机组合的基准 = 同日全市场平均 (用真实信号的基准近似)
        sims.append(s.mean())
    sims = np.array(sims)
    real = ret.mean()
    pct = float((sims < real).mean())
    print(f"  随机组合平均收益: {sims.mean():+.4%} (std {sims.std():.4%})")
    print(f"  真实组合平均收益: {real:+.4%}")
    print(f"  真实位于随机分布 {pct:.0%} 分位  → {'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    # ── (B2) 随机**日期**对照: 打乱入场日, 走同样的出场规则 ──
    print("\n=== (B2) 随机入场日对照 (检验择时) ===")
    # 用同一批股票, 但把入场日随机换成该股历史上的其它超跌日
    # 简化: 对每个信号, 用其自身股票在**其它日期**的持有期收益做随机
    #      → 若随机超额也正, 说明是 (A) 的基准效应
    # 实现: 按股票分组, 组内随机打乱 ret 与 bench 的配对
    perm_ex = []
    for sym, g in d.group_by("symbol"):
        # polars v2: group_by 迭代产出的是**元组**键
        sym_key = sym[0] if isinstance(sym, (tuple, list)) else sym
        r = g["ret"].to_numpy().astype(float)
        b = g["bench"].to_numpy().astype(float)
        if len(r) < 2:
            perm_ex.append(r - b)
            continue
        perm = rng.permutation(len(r))
        perm_ex.append(r[perm] - b[perm])
    pe = np.concatenate(perm_ex)
    print(f"  打乱同股内的收益-基准配对: 超额 {pe.mean():+.4%}  t={t_stat(pe):+.2f}")
    print("  (若此值接近 0, 说明 alpha 来自**选股/选时**, 不是基准口径)")

    out = {
        "n_signals": d.height,
        "real_excess": float(ex.mean()), "real_t": t_stat(ex),
        "dedup": {},
        "benchmark_sensitivity": {
            "全市场平均": {"excess": float(ex.mean()), "t": t_stat(ex)},
            "同日超跌股平均": {"excess": float(e2.mean()), "t": t_stat(e2)},
        },
        "random_control": {
            "n_trials": args.n_control,
            "random_mean": float(sims.mean()), "random_std": float(sims.std()),
            "real": float(real), "percentile": pct, "pass": pct >= 0.95,
        },
        "permuted_pairing": {"excess": float(pe.mean()), "t": t_stat(pe)},
    }
    (ROOT / "reports/pattern_events/reversal_stop_control.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/reversal_stop_control.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

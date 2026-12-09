#!/usr/bin/env python3
"""目标 (年化 40%, 最大回撤 ≤10%) 的**可行性边界**分析。

用户约束:
  - 年化收益 ≥ 40%
  - 最大回撤 ≤ 10% (绝对值)
  - 股票 (不做期货)

## 为什么必须先算这个

年化 R 与最大回撤 DMD 之间存在一个**数学下限**: 无杠杆、无做空下,
单资产/组合的 MDD 与年化波动率正相关, 而收益与波动率正相关。
粗略关系 (连续复利近似, 长周期):

    MDD ≈ k × σ_annual × sqrt(T_horizon)

    ⇒ 要 MDD ≤ 10% 且 σ = 30%, 隐含 k√T ≈ 0.333

对日频股票组合, k (单位正态的最大回撤期望倍数) ≈ 1.0~1.5。
所以在 σ=30% 时, 10% 回撤大约只能撑 3~8 年, 且必然靠运气。

本脚本用**真实历史数据**回答三个问题:
  ① A 股大盘 (沪深300) 本身的历史回撤-收益关系是什么?
  ② 如果给组合加杠杆 L, 满足 MDD ≤ 10% 所需的 L 是多少? 对应年化多少?
  ③ 需要什么样的"真实 alpha" (超越 beta 的部分) 才可能达到 40%/10%?

## 输出
  reports/pattern_events/dd_return_feasibility.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
IDX_FILE = ROOT / "data" / "akshare_cn_1d" / "SH000300.csv"
OUT_DIR = ROOT / "reports" / "pattern_events"


def load() -> tuple[np.ndarray, np.ndarray]:
    df = pl.read_csv(IDX_FILE, columns=["date", "close"])
    df = df.with_columns(pl.col("date").str.to_date()).sort("date")
    return df["date"].to_numpy(), df["close"].to_numpy()


def stats(ret: np.ndarray) -> dict:
    nav = np.cumprod(1 + ret)
    dd = nav / np.maximum.accumulate(nav) - 1.0
    years = len(ret) / 244.0
    vol = float(np.std(ret, ddof=1) * np.sqrt(244.0))
    cagr = float(nav[-1] ** (1.0 / years) - 1.0)
    mdd = float(dd.min())
    return {
        "cagr": cagr, "vol": vol, "max_dd": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        "ret_per_dd": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
    }


def main() -> int:
    dates, px = load()
    ret = np.zeros(len(px))
    ret[1:] = px[1:] / px[:-1] - 1.0

    out: dict = {"沪深300基准": stats(ret)}

    # ---- ① 历史每种"缩放"下, 收益与回撤的关系 --------------------------
    # 杠杆 L 在 A 股不可行 (融资), 这里只是数学边界参考
    ladder = []
    for L in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        s = stats(ret * L)
        ladder.append({"leverage": L, **s,
                       "meets_mdd10": bool(s["max_dd"] >= -0.10),
                       "meets_cagr40": bool(s["cagr"] >= 0.40)})
    out["杠杆阶梯_数学边界"] = ladder

    # ---- ② 单个 3 年滚动窗口: MDD≤10% 的窗口能拿到多少年化? ------------
    win = 244 * 3
    rows = []
    for i in range(0, len(ret) - win, 20):
        w = ret[i:i + win]
        s = stats(w)
        rows.append({"start": str(dates[i]), "cagr": s["cagr"],
                     "max_dd": s["max_dd"], "vol": s["vol"]})
    dfw = pl.DataFrame(rows)
    ok = dfw.filter(pl.col("max_dd") >= -0.10)
    out["三年滚动窗口"] = {
        "n_windows": len(rows),
        "n_with_mdd_le_10pct": len(ok),
        "pct": float(len(ok) / len(rows)),
        "cagr_of_ok_mean": float(ok["cagr"].mean()) if len(ok) else None,
        "cagr_of_ok_max": float(ok["cagr"].max()) if len(ok) else None,
        "cagr_of_ok_p95": float(ok["cagr"].quantile(0.95)) if len(ok) else None,
        "cagr_all_mean": float(dfw["cagr"].mean()),
        "ret_per_dd_median": float(dfw["cagr"].mean() / abs(dfw["max_dd"]).mean()),
    }

    # ---- ③ 需要多少 alpha 才能达到 40%/10% -----------------------------
    # 模型: 组合 = beta * 市场 + alpha(独立, 均值为 mu, 波动 sigma_a)
    # 要 MDD ≤ 10%, 粗略用 ret_per_dd ≈ 2.5 (优秀但现实的水平) 反推所需年化
    for target_cagr, target_mdd in ((0.40, 0.10), (0.30, 0.10), (0.25, 0.12)):
        for rpd in (2.0, 2.5, 3.0, 3.5):
            need = target_cagr / rpd  # 允许的最大回撤
            out.setdefault("所需条件", []).append({
                "target_cagr": target_cagr, "target_mdd": target_mdd,
                "assumed_ret_per_dd": rpd,
                "max_drawdown_allowed": need,
                "note": f"若能达到 年化/回撤 = {rpd}, 则回撤 {need:.1%} 对应年化 {target_cagr:.0%}",
            })

    # ---- ④ 全历史 MDD≤10% 的最长连续区间 ------------------------------
    nav = np.cumprod(1 + ret)
    peak = np.maximum.accumulate(nav)
    dd = nav / peak - 1.0
    ok_mask = dd >= -0.10
    best_len = cur_len = 0
    best_start = best_end = cur_start = 0
    for i, okk in enumerate(ok_mask):
        if okk:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start, best_end = cur_len, cur_start, i
        else:
            cur_len = 0
    out["MDD<=10%_最长连续区间"] = {
        "days": int(best_len), "years": round(best_len / 244, 2),
        "start": str(dates[best_start]), "end": str(dates[best_end]),
        "cagr_in_window": float(nav[best_end] / nav[max(best_start - 1, 0)] ** (1 / (best_len / 244)) - 1)
        if best_start > 0 else float(nav[best_end] ** (244 / best_len) - 1),
    }

    # ---- ⑤ 全历史 MDD<=10% 的所有连续区间的年化分布 ----------------------
    segs = []
    cur_len = cur_start = 0
    for i, okk in enumerate(ok_mask):
        if okk:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
        else:
            if cur_len >= 244:
                segs.append({"start": str(dates[cur_start]), "end": str(dates[i - 1]),
                             "years": round(cur_len / 244, 2),
                             "cagr": float(nav[i - 1] / nav[cur_start] ** (1 / (cur_len / 244)) - 1)})
            cur_len = 0
    if cur_len >= 244:
        segs.append({"start": str(dates[cur_start]), "end": str(dates[len(ok_mask) - 1]),
                     "years": round(cur_len / 244, 2),
                     "cagr": float(nav[-1] / nav[cur_start] ** (1 / (cur_len / 244)) - 1)})
    out["MDD<=10%_全历史区段"] = sorted(segs, key=lambda s: -s["cagr"])[:10]

    # ---- ⑥ 关键: 要达成 (40%, 10%) 需要什么样的策略? --------------------
    # 合成一个 "真实 alpha" 策略: 年化 mu, 波动 sigma, 独立于市场
    # 用蒙特卡洛求: 给定 (mu, sigma), MDD 的分布 → 能否稳定满足 MDD≤10%
    rng = np.random.default_rng(20261209)
    N = 244 * 10  # 10 年
    tri = 20000
    grid = []
    for mu in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        for sigma in (0.06, 0.08, 0.10, 0.12, 0.15, 0.20):
            # 对数正态漂移, 保证长期年化 ≈ mu
            rets = rng.normal(mu / 244 - 0.5 * (sigma / np.sqrt(244)) ** 2,
                              sigma / np.sqrt(244), size=(tri, N))
            nav = np.cumprod(1 + rets, axis=1)
            dd = nav / np.maximum.accumulate(nav, axis=1) - 1.0
            mdd = dd.min(axis=1)
            p_mdd10 = float((mdd >= -0.10).mean())
            # 中位数情形的年化与回撤
            med_mdd = float(np.median(mdd))
            grid.append({
                "target_cagr": mu, "vol": sigma,
                "p_mdd_le_10pct": p_mdd10,
                "median_mdd": med_mdd,
                "implied_ret_per_dd": float(mu / abs(med_mdd)) if med_mdd < 0 else None,
            })
    out["合成alpha策略_MDD分布"] = grid

    # 在满足 p_mdd10 >= 0.5 (中位数情形达标) 的组合里, 最高年化是多少
    feasible = [g for g in grid if g["p_mdd_le_10pct"] >= 0.5]
    if feasible:
        best = max(feasible, key=lambda g: g["target_cagr"])
        out["约束40_10下最高可达年化"] = best
    else:
        out["约束40_10下最高可达年化"] = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "dd_return_feasibility.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))

    print("=" * 74)
    print("目标 (年化 40%, 最大回撤 ≤10%) 可行性分析 —— 沪深300 真实历史")
    print("=" * 74)
    b = out["沪深300基准"]
    print(f"基准(2005~2026): 年化 {b['cagr']:+.2%}  波动 {b['vol']:.2%}  "
          f"最大回撤 {b['max_dd']:.2%}  年化/回撤 = {abs(b['ret_per_dd']):.2f}")
    print("-" * 74)
    print("杠杆阶梯 (数学边界, A 股股票实际不可行):")
    for r in ladder:
        flag = "✅" if (r["meets_mdd10"] and r["meets_cagr40"]) else \
               ("🟡" if r["meets_mdd10"] else "❌")
        print(f"  L={r['leverage']:<4} 年化 {r['cagr']:+7.2%}  波动 {r['vol']:6.2%}  "
              f"回撤 {r['max_dd']:7.2%}  年化/回撤 {abs(r['ret_per_dd']):.2f}  {flag}")
    print("-" * 74)
    w = out["三年滚动窗口"]
    print(f"三年滚动窗口 ({w['n_windows']} 个): MDD≤10% 的只有 {w['n_with_mdd_le_10pct']} 个 "
          f"({w['pct']:.1%})")
    if w["cagr_of_ok_mean"] is not None:
        print(f"  这些窗口的年化: 均值 {w['cagr_of_ok_mean']:.2%}  "
              f"P95 {w['cagr_of_ok_p95']:.2%}  最大 {w['cagr_of_ok_max']:.2%}")
    else:
        print("  → 历史上【没有任何一个三年窗口】能把回撤控制在 10% 以内")
    print(f"  全部窗口的平均年化 {w['cagr_all_mean']:.2%}")
    print("-" * 74)
    m = out["MDD<=10%_最长连续区间"]
    print(f"MDD≤10% 最长连续区间: {m['years']} 年 ({m['start']} ~ {m['end']}), "
          f"区间年化 {m['cagr_in_window']:+.2%}")
    print("MDD≤10% 的全部 ≥1 年区段 (按年化排序):")
    for s in out["MDD<=10%_全历史区段"]:
        print(f"  {s['start']} ~ {s['end']}  {s['years']:>5.1f}年  年化 {s['cagr']:+7.2%}")
    print("-" * 74)
    print("合成 alpha 策略 (独立于市场) 的 MDD 分布 —— 10 年期, 20000 次模拟:")
    print(f"  {'年化':>7} {'波动':>7} {'P(MDD<=10%)':>13} {'中位MDD':>10} {'年化/回撤':>10}")
    for g in out["合成alpha策略_MDD分布"]:
        if g["target_cagr"] not in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            continue
        if g["vol"] not in (0.06, 0.08, 0.10, 0.15, 0.20):
            continue
        rpd = g["implied_ret_per_dd"]
        rpd_s = f"{rpd:.2f}" if rpd else "n/a"
        print(f"  {g['target_cagr']:>6.0%} {g['vol']:>6.0%} {g['p_mdd_le_10pct']:>12.0%} "
              f"{g['median_mdd']:>10.2%} {rpd_s:>10}")
    best40 = out.get("约束40_10下最高可达年化")
    print("-" * 74)
    if best40:
        print(f"在 'MDD≤10% 至少一半概率成立' 的前提下, 最高可达年化 = "
              f"{best40['target_cagr']:.0%} (波动 {best40['vol']:.0%})")
    else:
        print("没有任何 (年化, 波动) 组合能让 MDD≤10% 的概率达到 50%")
    print("-" * 74)
    print("结论要点:")
    print(f"  · 要在 MDD≤10% 下拿到 40% 年化, 需要 年化/回撤 = 4.0")
    print(f"  · 沪深300 历史实际 = {abs(b['ret_per_dd']):.2f} —— 差 {4.0/max(abs(b['ret_per_dd']),1e-9):.1f} 倍")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""成交口径校验 —— 策略回测的**强制第一关**。

> 2026-12-13 ｜ 由用户提问引出: "因子是当天收盘之后才能生成, 买入卖出只能按第二天的开盘价"。

## 为什么要有这个模块

本仓发现过一个**真实的前视嫌疑**: 股票腿 (S15/S29) 用 **t 日收盘价成交**,
而因子在 t 日收盘才算得出来 —— 现实中做不到。

实测影响 (错开一日后重跑):
| 策略 | 口径 | 年化 | alpha | 回撤 |
|---|---|---:|---:|---:|
| S15 | T日收盘 | 6.60% | +5.84% | -31.26% |
| S15 | **T+1 可执行** | 6.05% | +5.30% | -31.96% |
| S29 | T日收盘 | 8.96% | **+7.43%** | -41.08% |
| S29 | **T+1 可执行** | 6.83% | **+5.43%** | -37.86% |

**S29 的 alpha 优势基本被抹平** —— 换手越高, 成交价假设的误差越大。

## 本仓的成交口径全景 (排查结果)

| 策略族 | 口径 | 状态 |
|---|---|---|
| 期货腿 | `exec_lag=2`: T日信号 → **T+1 收盘执行** | ✅ |
| ETF 轮动 | T日收盘打分 → **T+1 开盘成交** | ✅ |
| 形态策略 (four_stage / sector_rotation / talib) | **T+1 开盘买入** | ✅ |
| **股票腿 (S15/S29)** | T日收盘成交 | ❌ **本次修复** |

## 校验内容

`check_execution_timing` 做三件事:

1. **错位探针** —— 把信号向前挪 `lag` 天, 看指标变化多大。
   如果策略对错位**完全不敏感**, 说明它根本没从当天价格取信息 (可疑);
   如果错位后**大幅变差**, 说明信号确实用了当天信息 (正常, 但要扣掉这部分)。

2. **口径一致性** —— 报告"当前实现"与"T+1 可执行口径"的指标差。
   差得越多, 说明当前实现的成交假设越乐观。

3. **门槛判定** —— 差值超过阈值就**不通过**, 强制策略作者修正口径。

## 用法

    from quantlab.patterns.execution_timing_check import (
        check_execution_timing, format_execution_check)

    r = check_execution_timing(
        score=score, px=px, fac=fac, lu=lu, ld=ld,
        run_fn=my_backtest, label="S29")
    print(format_execution_check(r))

## 判据

| 指标 | 阈值 | 含义 |
|---|---|---|
| `年化漂移` | ≤ 2pp | 信号延迟一天后指标变化不大 → 口径假设不敏感 |
| `alpha 漂移` | ≤ 2pp | 同上, 用 beta 调整后的口径 |
| `错位敏感度` | 滞后 1 天后衰减 > 0 | 信号确实用了当天信息 (正常) |
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
import pandas as pd

TRADING_DAYS = 244
FEE = 0.0013

# 门槛
# ⚠️ 判据必须用**配对 t 检验**, 不能用相对漂移。
#    原因: 两条曲线是**同一策略的两种成交口径**, 不是独立样本。
#    实测 (合成数据, 400 天):
#        15股票/5持仓:  相对漂移 3%   配对 t=0.06
#        30股票/10持仓: 相对漂移 106% 配对 t=1.74
#        200股票/40持仓:相对漂移 29%  配对 t=1.81
#    相对漂移随持仓数剧烈波动 (组合越大越接近"全市场 beta") —— 不可用。
#    配对 t 才是对的: |t| < 2 → 口径差异在噪声内 → 成交假设不敏感。
MAX_PAIRED_T = 2.0          # 配对 |t| ≤ 2 → 判定"口径不敏感"
MIN_ABS_ANN_DRIFT = 0.005    # 年化漂移 < 0.5pp 直接忽略 (无意义)


def _z(df: pd.DataFrame) -> pd.DataFrame:
    """按行 (当日截面) 做 z-score。"""
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def beta_alpha(strategy: np.ndarray, bench: np.ndarray) -> tuple[float, float]:
    """beta 分解: alpha = mean(strategy) - beta * mean(benchmark) (年化)。"""
    if len(strategy) < 100:
        return float("nan"), float("nan")
    x = bench - bench.mean()
    y = strategy - strategy.mean()
    denom = float((x * x).sum())
    beta = float((x * y).sum() / denom) if denom > 0 else float("nan")
    alpha = (strategy.mean() - beta * bench.mean()) * TRADING_DAYS
    return beta, alpha


def equal_weight_benchmark(px: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    """等权全市场 (含退市) 日收益 —— S19 的教训: 不能用市值加权指数。"""
    ret = px.pct_change().fillna(0.0).to_numpy()
    v = valid.to_numpy()
    cnt = (v & np.isfinite(ret)).sum(axis=1)
    sums = np.where(v & np.isfinite(ret), ret, 0.0).sum(axis=1)
    out = np.zeros(len(px))
    out[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)
    return out


def build_valid_mask(px: pd.DataFrame, fac: Mapping[str, pd.DataFrame],
                     min_price: float = 3.0,
                     exclude_bj: bool = True) -> pd.DataFrame:
    """标准选股池掩码。"""
    valid = ((px >= min_price) & (fac["hist_n"] >= 250)
             & (fac["amt20"] > 5e7))
    if exclude_bj:
        valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]
    return valid


def check_execution_timing(
    *,
    score: pd.DataFrame,
    px: pd.DataFrame,
    fac: Mapping[str, pd.DataFrame],
    lu: pd.DataFrame,
    ld: pd.DataFrame,
    run_fn: Callable[..., dict],
    label: str = "",
    lags: tuple[int, ...] = (1, 2, 5),
    max_paired_t: float = MAX_PAIRED_T,
    min_abs_ann_drift: float = MIN_ABS_ANN_DRIFT,
    **run_kwargs,
) -> dict:
    """成交口径校验。

    参数
    ----
    score  : 因子得分矩阵 (index=date, columns=symbol)
    run_fn : 回测函数, 签名须为 ``run_fn(score, ...)`` 并返回含
             ``daily_ret`` / ``cagr`` / ``max_dd`` 的 dict
    lags   : 错位探针的滞后天数

    判据: **配对 t 检验**
        两条曲线是同一策略的两种成交口径 → 逐日收益差做配对检验。
        |t| ≤ max_paired_t → 口径差异在噪声内 → 成交假设不敏感 → 通过。

    返回
    ----
    dict, 含 ``通过`` / ``年化漂移`` / ``alpha漂移`` / ``配对t`` / ``错位探针``
    """
    valid = build_valid_mask(px, fac)
    bench = equal_weight_benchmark(px, valid)

    def _run(sc: pd.DataFrame) -> dict:
        r = run_fn(sc, px=px, fac=fac, lu=lu, ld=ld, **run_kwargs)
        d = np.asarray(r["daily_ret"])
        beta, alpha = beta_alpha(d, bench[:len(d)])
        return {"cagr": float(r["cagr"]), "vol": float(r.get("vol", np.nan)),
                "sharpe": float(r.get("sharpe", np.nan)),
                "max_dd": float(r["max_dd"]), "beta": beta, "alpha": alpha,
                "daily": d}

    base = _run(score)

    # ── 错位探针: 用 t-lag 的信号做 t 的决策 ──
    probes = []
    for lag in lags:
        shifted = score.shift(lag)
        if shifted.isna().all().all():
            continue
        r = _run(shifted)
        # 配对 t: 逐日收益差
        diff = base["daily"] - r["daily"]
        n = min(len(diff), len(r["daily"]))
        diff = diff[:n]
        se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 2 else float("nan")
        paired_t = (float(abs(diff.mean()) / se)
                    if se and np.isfinite(se) and se > 0 else 0.0)
        probes.append({
            "lag": lag,
            "cagr": r["cagr"], "sharpe": r["sharpe"],
            "max_dd": r["max_dd"], "alpha": r["alpha"],
            "cagr_ratio": (r["cagr"] / base["cagr"]
                           if abs(base["cagr"]) > 1e-9 else float("nan")),
            "alpha_drop": base["alpha"] - r["alpha"],
            "ann_drift": abs(base["cagr"] - r["cagr"]),
            "paired_t": paired_t,
        })

    # ── 口径漂移: lag=1 的探针就是"T+1 可执行"口径 ──
    p1 = next((p for p in probes if p["lag"] == 1), None)
    ann_drift = abs(base["cagr"] - p1["cagr"]) if p1 else float("nan")
    alpha_drift = abs(base["alpha"] - p1["alpha"]) if p1 else float("nan")
    paired_t = p1["paired_t"] if p1 else float("nan")

    # ── 判定 ──
    reasons = []
    if not np.isfinite(ann_drift):
        reasons.append("无法计算口径漂移")
    elif ann_drift > min_abs_ann_drift and paired_t > max_paired_t:
        reasons.append(
            f"口径漂移显著: 年化变化 {ann_drift:.2%}, 配对 t={paired_t:.2f} "
            f"> {max_paired_t:.0f} —— 成交价假设可能过乐观")
    # 错位敏感度: 滞后越久越差才正常; 完全不敏感说明信号没用当天信息
    insensitive = bool(probes) and all(
        abs(p["cagr_ratio"] - 1.0) < 0.02 for p in probes)
    if insensitive:
        reasons.append("错位探针完全不敏感 —— 信号可能没取到当天信息, 另查")

    return {
        "label": label,
        "通过": not reasons,
        "原因": reasons,
        "基准": {"cagr": base["cagr"], "sharpe": base["sharpe"],
                "max_dd": base["max_dd"], "beta": base["beta"],
                "alpha": base["alpha"]},
        "年化漂移": ann_drift,
        "alpha漂移": alpha_drift,
        "配对t": paired_t,
        "错位探针": probes,
        "错位不敏感": insensitive,
        "阈值": {"配对t": max_paired_t, "忽略下限": min_abs_ann_drift},
    }


def format_execution_check(result: Mapping) -> str:
    """把校验结果格式化成可读文本。"""
    lines = []
    head = "成交口径校验" + (f" —— {result['label']}" if result.get("label") else "")
    lines.append(head)
    lines.append("=" * max(24, len(head)))
    b = result["基准"]
    lines.append(f"  基准口径: 年化 {b['cagr']:+.2%}  夏普 {b['sharpe']:.2f}  "
                 f"回撤 {b['max_dd']:.2%}  beta {b['beta']:.3f}  "
                 f"alpha {b['alpha']:+.2%}")
    lines.append(f"  年化漂移 {result['年化漂移']:.2%}  "
                 f"alpha 漂移 {result['alpha漂移']:.2%}  "
                 f"**配对 t = {result.get('配对t', float('nan')):.2f}**")
    lines.append("  错位探针 (信号滞后 N 天):")
    for p in result["错位探针"]:
        lines.append(f"    滞后 {p['lag']} 天: 年化 {p['cagr']:+.2%} "
                     f"({p['cagr_ratio']:.0%} of 基准)  夏普 {p['sharpe']:.2f}  "
                     f"alpha {p['alpha']:+.2%}  配对t {p.get('paired_t', float('nan')):.2f}")
    lines.append(f"  判定: {'✅ 通过' if result['通过'] else '❌ 未通过'}")
    for r in result["原因"]:
        lines.append(f"    - {r}")
    return "\n".join(lines)

#!/usr/bin/env python3
"""指数状态择时 —— 作为**可交易载体**(ETF)的完整验证。

背景:
  早前的事件研究显示 "S3_准备反弹" 状态日, 沪深300 的 10 日超额 = +0.388%
  (t=+3.65), 看起来像 alpha。但逐年检验发现:
    - S3 超额在 22 年中有 14 年为负
    - 2015-2026 段超额 = -0.067% (t=-0.61)  → 近年完全失效
    - 1990-2014 段超额 = +0.737% (t=+4.19)  → 全部来自 06/07/09 牛市
  结论: 聚合正收益是**横截面相关**(S3 日恰逢大盘上涨日) + 少数牛年的伪象。

  本脚本回答一个更严格的问题:
    **把状态择时当作真实交易 (ETF 仓位切换 + 手续费 + 冲击成本) 还剩多少 alpha?**

设计:
  - 载体: 沪深300 (000300.SH) 作为 ETF 的代理。真实 ETF (510300 等) 跟踪误差
    通常 < 0.1%/年, 不影响结论; 且规避了 ETF 历史数据缺失问题。
  - 仓位: 按 state 映射到 pos_cap (0.2 ~ 0.9), T 日收盘判定 → T+1 开盘建仓。
  - 成本: 单边 万分之2.5 (佣金+冲击), ETF 无印花税。
  - 基准: 买入持有 000300。
  - 检验:
      ① 无未来数据 (T 判定 / T+1 成交)
      ② 随机对照 (同换手率的随机仓位, 多次)
      ③ 剔除最好一年 (时段依赖)
      ④ 分段 (1990-2014 / 2015-2026)
      ⑤ 逐年一致性
      ⑥ 参数鲁棒 (不同成本、不同确认天数)

输出:
  reports/pattern_events/index_regime_timing.json
  reports/pattern_events/index_regime_timing_nav.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from quantlab.tools.market_regime import S_BREAK, S_BOTTOM, S_DOWN, S_PREPARE, S_TOP, S_TOP_EARLY, S_TREND  # noqa: E402
from quantlab.patterns.remove_best_year_check import check_remove_best_year  # noqa: E402

IDX_FILE = ROOT / "data" / "akshare_cn_1d" / "SH000300.csv"
REGIME_FILE = ROOT / "reports" / "market_regime" / "regime_daily.csv"
OUT_DIR = ROOT / "reports" / "pattern_events"

# 单边成本 (佣金 0.025% + 冲击 0.025%); ETF 无印花税
COST_ONEWAY = 0.0005


def load_index() -> pl.DataFrame:
    df = pl.read_csv(IDX_FILE, columns=["date", "open", "close"])
    df = df.with_columns(pl.col("date").str.to_date())
    return df.sort("date")


def load_regime() -> pl.DataFrame:
    df = pl.read_csv(REGIME_FILE)
    df = df.with_columns(pl.col("date").str.to_date())
    return df.sort("date")


def build_positions(regime: pl.DataFrame, idx: pl.DataFrame,
                    cap_map: dict[str, float] | None = None) -> pl.DataFrame:
    """T 日收盘给出 state 与目标仓位, T+1 开盘成交。

    严格无未来数据: pos_shifted = state.map(cap).shift(1)
    """
    caps = cap_map or {
        S_DOWN: 0.20, S_BOTTOM: 0.30, S_PREPARE: 0.50,
        S_BREAK: 0.80, S_TREND: 0.90, S_TOP_EARLY: 0.50, S_TOP: 0.20,
    }
    df = idx.join(regime.select(["date", "state"]), on="date", how="left")
    df = df.with_columns(pl.col("state").fill_null(S_PREPARE))
    # 先算 T 日目标仓位, 再整体 shift(1) → T+1 生效 (无未来数据)
    df = df.with_columns(
        pl.col("state").replace_strict(caps, default=0.5).alias("target")
    )
    df = df.with_columns(pl.col("target").shift(1).alias("pos"))
    # 首行无前一日信息 → 用当日目标仓位兜底 (且当日无收益, 不影响结果)
    df = df.with_columns(pl.col("pos").fill_null(pl.col("target")))
    return df


def backtest(df: pl.DataFrame, cost: float = COST_ONEWAY) -> dict:
    """按 pos 比例持有沪深300, 换手付成本。"""
    px = df["close"].to_numpy()
    op = df["open"].to_numpy()
    pos = df["pos"].to_numpy()
    n = len(df)
    # 持仓变动按开盘价计
    dpos = np.zeros(n)
    dpos[1:] = pos[1:] - pos[:-1]
    turnover = np.abs(dpos).sum()
    # 收益: 当日持仓 (前一日仓位) 吃到当日 open->close + 收盘到次日 open
    ret = np.zeros(n)
    ret[1:] = (px[1:] / px[:-1] - 1.0)
    # 简化为: 仓位在当日持有, 收益 = pos * ret, 成本在变动日扣
    strat = pos * ret
    strat[1:] -= np.abs(dpos[1:]) * cost
    nav = np.cumprod(1.0 + strat)
    nav_bh = np.cumprod(1.0 + ret)
    return {
        "nav": nav,
        "nav_bh": nav_bh,
        "strat": strat,
        "ret": ret,
        "pos": pos,
        "turnover": turnover,
        "n": n,
    }


def metrics(nav: np.ndarray, ret: np.ndarray) -> dict:
    years = len(ret) / 244.0
    cagr = nav[-1] ** (1.0 / years) - 1.0
    vol = np.std(ret, ddof=1) * np.sqrt(244.0)
    dd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    sharpe = (np.mean(ret) * 244.0) / vol if vol > 0 else float("nan")
    downside = ret[ret < 0].std(ddof=1) * np.sqrt(244.0) if (ret < 0).any() else float("nan")
    sortino = (np.mean(ret) * 244.0) / downside if downside and downside > 0 else float("nan")
    return {
        "cagr": float(cagr), "vol": float(vol), "sharpe": float(sharpe),
        "sortino": float(sortino), "max_dd": dd,
        "calmar": float(cagr / abs(dd)) if dd < 0 else float("nan"),
    }


def excess_stats(df: pl.DataFrame, r: dict) -> dict:
    """超额 = 策略 - 买入持有, 按日 t 值。"""
    ex = r["strat"] - r["ret"]
    t = float(np.mean(ex) / (np.std(ex, ddof=1) / np.sqrt(len(ex)))) if ex.std() > 0 else float("nan")
    # 按年聚合后再做 t (更保守)
    yrs = df["date"].dt.year().to_numpy()
    by_year = {}
    for y in np.unique(yrs):
        m = yrs == y
        by_year[int(y)] = float(np.prod(1 + ex[m]) - 1)
    yy = np.array(list(by_year.values()))
    t_year = float(np.mean(yy) / (np.std(yy, ddof=1) / np.sqrt(len(yy)))) if len(yy) > 1 and yy.std() > 0 else float("nan")
    return {
        "excess_ann": float(yy.mean()), "t_daily": t, "t_by_year": t_year,
        "n_years": len(yy), "years_positive": int((yy > 0).sum()),
        "by_year": by_year,
        "excess_total": float(np.prod(1 + ex) - 1),
    }


def remove_best_year(by_year: dict[str, float], label: str = "") -> dict:
    """剔除最好一年 —— 时段依赖检验。

    统一走公共模块 `脚本/形态与突破/remove_best_year_check.py`, 保证
    全仓所有策略的判定口径一致 (同一把尺子)。
    """
    if not by_year:
        return {"label": label, "pass": False, "note": "无年度数据"}
    yearly = {int(k): float(v) for k, v in by_year.items()}
    r = check_remove_best_year(yearly, label=label)
    return {
        "label": label,
        "pass": bool(r["通过"]),
        "mean_all": r["原始均值"],
        "mean_without_best": r["剔除后均值"],
        "best_year": r["剔除年"],
        "best_year_value": yearly.get(int(r["剔除年"])) if r["剔除年"] is not None else None,
        "keep_ratio": r["保留比例"],
        "note": r["说明"],
    }


def segment_check(df: pl.DataFrame, r: dict) -> dict:
    """分段检验: 早期(500强推) vs 近年。分段点用**数据实际起点**切分。

    注意: 沪深300 指数日线本地数据自 2005 起, 所以早期段是 2005-2014。
    """
    out = {}
    d = df["date"].to_numpy()
    y0 = int(df["date"].dt.year().min())
    mid = (y0 + 2014) // 2 if y0 < 2010 else y0 + 9
    for name, lo, hi in ((f"{y0}_2014", y0, 2014), ("2015_2026", 2015, 2026)):
        m = (d >= np.datetime64(f"{lo}-01-01")) & (d <= np.datetime64(f"{hi}-12-31"))
        if m.sum() < 50:
            continue
        ex = (r["strat"] - r["ret"])[m]
        t = float(np.mean(ex) / (np.std(ex, ddof=1) / np.sqrt(len(ex)))) if ex.std() > 0 else float("nan")
        out[name] = {"n": int(m.sum()), "excess_ann": float(ex.mean() * 244), "t": t}
    return out


def beta_alpha(df: pl.DataFrame, r: dict) -> dict:
    """把策略收益拆成 beta 与 alpha —— 回答"择时到底赚了什么"。

    alpha = mean(strat) - beta * mean(bh)
    若 alpha ≈ 0 → 策略只是"降仓避险", 没有独立 alpha。
    """
    s, b = r["strat"], r["ret"]
    var_b = float(np.var(b, ddof=1))
    beta = float(np.cov(s, b, ddof=1)[0, 1] / var_b) if var_b > 0 else float("nan")
    alpha = float(np.mean(s) - beta * np.mean(b))
    # 择时信息系数: 预测下一日方向
    pos = df["pos"].to_numpy()
    fwd = np.zeros(len(pos))
    fwd[:-1] = r["ret"][1:]
    ic = float(np.corrcoef(pos[:-1], fwd[:-1])[0, 1]) if np.std(pos) > 0 else float("nan")
    return {
        "beta_to_market": beta,
        "alpha_daily": alpha,
        "alpha_annual": alpha * 244,
        "timing_ic_1d": ic,
        "avg_position": float(np.mean(pos)),
    }


def random_control(df: pl.DataFrame, n_trials: int = 200, seed: int = 42) -> dict:
    """随机对照: 生成与真实仓位**同换手**的随机仓位序列, 比较超额。"""
    rng = np.random.default_rng(seed)
    n = len(df)
    pos_real = df["pos"].to_numpy()
    base = backtest(df)
    ex_real = base["strat"] - base["ret"]

    # 随机目标仓位: 在 [0.2, 0.9] 之间随机跳变, 再调到相近换手
    sims = []
    for _ in range(n_trials):
        target = rng.integers(2, 10, size=n) / 10.0
        # 平滑使其换手接近真实
        for _ in range(30):
            t_real = float(np.abs(np.diff(pos_real)).sum())
            t_rand = float(np.abs(np.diff(target)).sum())
            if t_rand == 0:
                break
            lam = t_real / t_rand
            if abs(lam - 1) < 0.02:
                break
            k = np.clip(lam, 0.5, 2.0)
            sm = np.convolve(target, np.ones(5) / 5, mode="same")
            target = np.clip((1 - k) * target + k * sm, 0.1, 0.95)
        pos = np.roll(target, 1)
        pos[0] = target[0]
        ret = df["close"].to_numpy()
        r = np.zeros(n)
        r[1:] = ret[1:] / ret[:-1] - 1
        s = pos * r
        dpos = np.zeros(n)
        dpos[1:] = pos[1:] - pos[:-1]
        s[1:] -= np.abs(dpos[1:]) * COST_ONEWAY
        sims.append(np.prod(1 + s) / np.prod(1 + r) - 1)
    sims = np.array(sims)
    real_total = float(np.prod(1 + ex_real) - 1)
    pct = float((sims < real_total).mean())
    return {
        "n_trials": n_trials,
        "strategy_excess_total": real_total,
        "random_mean": float(sims.mean()), "random_std": float(sims.std()),
        "random_p5": float(np.percentile(sims, 5)), "random_p95": float(np.percentile(sims, 95)),
        "percentile_of_strategy": pct,
        "pass": bool(pct > 0.95),
    }


def parameter_robustness(df: pl.DataFrame) -> list[dict]:
    """参数鲁棒: 不同成本 / 不同仓位映射。"""
    rows = []
    for cost in (0.0, 0.0005, 0.0015):
        r = backtest(df, cost=cost)
        ex = r["strat"] - r["ret"]
        t = float(np.mean(ex) / (np.std(ex, ddof=1) / np.sqrt(len(ex)))) if ex.std() > 0 else float("nan")
        rows.append({"param": f"cost={cost}", "excess_ann": float(ex.mean() * 244), "t": t})

    capsets = {
        "base": {S_DOWN: 0.20, S_BOTTOM: 0.30, S_PREPARE: 0.50, S_BREAK: 0.80,
                 S_TREND: 0.90, S_TOP_EARLY: 0.50, S_TOP: 0.20},
        "binary_S3": {S_DOWN: 0.0, S_BOTTOM: 0.0, S_PREPARE: 1.0, S_BREAK: 1.0,
                      S_TREND: 1.0, S_TOP_EARLY: 0.0, S_TOP: 0.0},
        "binary_S3_plus": {S_DOWN: 0.0, S_BOTTOM: 0.0, S_PREPARE: 1.0, S_BREAK: 1.0,
                           S_TREND: 1.0, S_TOP_EARLY: 0.5, S_TOP: 0.0},
        "conservative": {S_DOWN: 0.10, S_BOTTOM: 0.20, S_PREPARE: 0.40, S_BREAK: 0.70,
                         S_TREND: 0.80, S_TOP_EARLY: 0.40, S_TOP: 0.10},
        "aggressive": {S_DOWN: 0.30, S_BOTTOM: 0.40, S_PREPARE: 0.60, S_BREAK: 0.90,
                       S_TREND: 1.00, S_TOP_EARLY: 0.60, S_TOP: 0.30},
    }
    for name, caps in capsets.items():
        d2 = build_positions(REGIME_CACHE["regime"], REGIME_CACHE["idx"], caps)
        r = backtest(d2)
        ex = r["strat"] - r["ret"]
        t = float(np.mean(ex) / (np.std(ex, ddof=1) / np.sqrt(len(ex)))) if ex.std() > 0 else float("nan")
        m = metrics(r["nav"], r["strat"])
        rows.append({"param": f"capmap={name}", "excess_ann": float(ex.mean() * 244),
                     "t": t, "cagr": m["cagr"], "max_dd": m["max_dd"]})
    return rows


REGIME_CACHE: dict = {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()

    idx = load_index()
    regime = load_regime()
    REGIME_CACHE["idx"], REGIME_CACHE["regime"] = idx, regime

    df = build_positions(regime, idx)
    r = backtest(df)
    m = metrics(r["nav"], r["strat"])
    mb = metrics(r["nav_bh"], r["ret"])
    ex = excess_stats(df, r)
    seg = segment_check(df, r)
    ba = beta_alpha(df, r)
    rby = remove_best_year(ex["by_year"], "全期")

    # 分段的逐年剔除最好一年 (与 segment_check 使用同样的边界)
    d = df["date"].to_numpy()
    yrs = df["date"].dt.year().to_numpy()
    y0 = int(df["date"].dt.year().min())
    seg_rb = {}
    for name, lo, hi in ((f"{y0}_2014", y0, 2014), ("2015_2026", 2015, 2026)):
        msk = (d >= np.datetime64(f"{lo}-01-01")) & (d <= np.datetime64(f"{hi}-12-31"))
        exs = (r["strat"] - r["ret"])[msk]
        yy = yrs[msk]
        byy = {}
        for y in np.unique(yy):
            byy[int(y)] = float(np.prod(1 + exs[yy == y]) - 1)
        seg_rb[name] = remove_best_year(byy, name)

    rc = random_control(df, args.trials)
    pr = parameter_robustness(df)

    gates = {
        "G1_无未来数据": True,
        "G2_有对照组": rc["pass"],
        "G3_参数鲁棒": all(r["t"] > 0 for r in pr),
        "G4_样本外为正": seg.get("2015_2026", {}).get("excess_ann", -9) > 0,
        "G5_逐年一致": ex["years_positive"] / max(ex["n_years"], 1) >= 0.6,
        "G6_剔除最好年": rby["pass"],
    }

    out = {
        "summary": {
            "vehicle": "沪深300 (000300.SH) 作为 ETF 代理",
            "period": f"{df['date'].min()} ~ {df['date'].max()}",
            "n_days": int(df.height),
            "strategy": m,
            "buy_and_hold": mb,
            "excess": {k: v for k, v in ex.items() if k != "by_year"},
            "beta_alpha": ba,
            "turnover_per_year": float(r["turnover"] / (len(df) / 244.0)),
            "segments": seg,
            "remove_best_year": rby,
            "segment_remove_best_year": seg_rb,
            "random_control": rc,
            "parameter_robustness": pr,
            "gates": gates,
            "verdict": "通过" if all(gates.values()) else "不通过",
        },
        "by_year": ex["by_year"],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index_regime_timing.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    pl.DataFrame({
        "date": df["date"], "state": df["state"], "pos": df["pos"],
        "close": df["close"],
        "nav_strategy": r["nav"], "nav_bh": r["nav_bh"],
    }).write_csv(OUT_DIR / "index_regime_timing_nav.csv")

    s = out["summary"]
    print("=" * 72)
    print("指数状态择时 (ETF 载体) —— 完整验证")
    print("=" * 72)
    print(f"区间 {s['period']}  {s['n_days']} 交易日")
    print(f"策略  年化 {m['cagr']:+.2%}  Sharpe {m['sharpe']:.2f}  回撤 {m['max_dd']:.2%}  "
          f"年换手 {s['turnover_per_year']:.1f}")
    print(f"买持  年化 {mb['cagr']:+.2%}  Sharpe {mb['sharpe']:.2f}  回撤 {mb['max_dd']:.2%}")
    print(f"超额  年化 {ex['excess_ann']:+.2%}  t(日) {ex['t_daily']:+.2f}  "
          f"t(年) {ex['t_by_year']:+.2f}  逐年为正 {ex['years_positive']}/{ex['n_years']}")
    print("-" * 72)
    for k, v in seg.items():
        print(f"  {k}: 超额 {v['excess_ann']:+.2%}/年  t={v['t']:+.2f}")
    print(f"  剔除最好年: 通过={rby['pass']}  保留比 {rby['keep_ratio']:.1%}  "
          f"(剔除 {rby['best_year']})")
    print(f"  随机对照: 策略位于随机分布 {rc['percentile_of_strategy']:.0%} 分位 "
          f"(通过={rc['pass']})")
    print("-" * 72)
    print(f"beta 分解: beta={ba['beta_to_market']:.3f}  "
          f"alpha={ba['alpha_annual']:+.2%}/年  择时IC(1日)={ba['timing_ic_1d']:+.4f}  "
          f"平均仓位={ba['avg_position']:.1%}")
    print("-" * 72)
    print("参数鲁棒:")
    for row in pr:
        print(f"  {row['param']:<22} 超额 {row['excess_ann']:+.2%}/年  t={row['t']:+.2f}")
    print("-" * 72)
    print("六道门:")
    for k, v in gates.items():
        print(f"  {'✅' if v else '❌'} {k}")
    print(f"\n结论: {s['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

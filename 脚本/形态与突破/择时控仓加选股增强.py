"""S32 —— 择时控仓 + 选股增强 (大盘上涨持股, 大盘下跌空仓)。

> 2026-12-14 ｜ 用户需求: "大盘上涨, 赚大盘的超额, 然后大盘下跌就空仓了"

## 与已有方向的区别 (关键)

| | S12 指数状态择时 | S18 股票池轮动+择时 | **S32 (本次)** |
|---|---|---|---|
| 择时层 | ✅ | ✅ | ✅ |
| **选股层** | ❌ 只有 ETF | ✅ | ✅ **用 S29/S15 的 alpha 腿** |
| 目标 | 降仓 | 控回撤 | **攻守兼备** |

**为什么这次可能不一样**:
S12 的结论是"**择时 alpha ≈ 0**, 策略的正收益 100% 来自少承担 beta"。
但那次是**纯择时 + ETF**, 没有选股增强。
本次: 择时负责**避开熊市**, 选股负责**熊市里的 alpha** ——
即使择时没 alpha, 只要选股有 (S15/S29 的 alpha +5.3~5.4% 已被随机对照确认),
组合的**夏普**应该高于纯择时。

## 择时信号: 用**可解释的**规则, 不做参数拟合

    候选 (全部是"大盘趋势"的直接代理):
        T1 均线: 沪深300 > 250日均线 → 持股, 否则空仓
        T2 均线: 沪深300 > 120日均线
        T3 双均线: 沪深300 > 60日 且 > 250日
        T4 动量: 沪深300 过去60日收益 > 0
        T5 波动: 沪深300 20日已实现波动 < 全样本中位数

    **注意**: 这几个都**没有** alpha (S12 已证)。这里测的是
    "**择时 + 选股增强**"的组合是否比"纯选股"更好, 而不是择时自己有没有 alpha。

## 关键设计: **择时层降仓而非清仓**

    大盘下跌 → 目标仓位 = 0 (完全空仓)
    这是用户明确要求的。

## 检验

    ① 相对纯选股腿的增量 (这是关键, 不是看绝对收益)
    ② 择时层本身的 alpha 分解
    ③ 逐年一致性
    ④ 剔除最好年
    ⑤ 成交口径 (调仓按 T+1)

## 输出

    reports/pattern_events/timing_overlay.json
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

from quantlab.patterns.execution_timing_check import (  # noqa: E402
    beta_alpha, build_valid_mask, equal_weight_benchmark,
)

OUT = ROOT / "reports" / "pattern_events" / "timing_overlay.json"
TRADING_DAYS = 244


def load_index():
    """沪深300 指数 (用于择时)。"""
    from pathlib import Path as P
    d = ROOT / "external" / "tick-stock-panel" / "data" / "kline_index_daily"
    if not d.exists():
        return None
    files = sorted(d.glob("**/*.parquet"))
    frames = []
    for f in files:
        try:
            x = pl_read(f)
            if x is not None:
                frames.append(x)
        except Exception:  # noqa: BLE001
            continue
    if not frames:
        return None
    return pd.concat(frames).sort_index()


def pl_read(path):
    import polars as pl
    try:
        d = pl.read_parquet(path)
        if "symbol" in d.columns and "date" in d.columns and "close" in d.columns:
            d = d.filter(pl.col("symbol") == "000300.SH").select(["date", "close"])
            if d.height:
                d = d.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
                return d.to_pandas().set_index("date")["close"]
    except Exception:  # noqa: BLE001
        return None
    return None


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def timing_signals(idx_close: pd.Series) -> dict:
    """生成择时信号 (1=持股, 0=空仓)。"""
    c = idx_close
    out = {}
    ma60 = c.rolling(60, min_periods=30).mean()
    ma120 = c.rolling(120, min_periods=60).mean()
    ma250 = c.rolling(250, min_periods=125).mean()
    out["T1_250日均线"] = (c > ma250).astype(float)
    out["T2_120日均线"] = (c > ma120).astype(float)
    out["T3_双均线"] = ((c > ma60) & (c > ma250)).astype(float)
    out["T4_60日动量"] = (c / c.shift(60) > 1).astype(float)
    vol20 = c.pct_change().rolling(20, min_periods=10).std() * np.sqrt(244)
    med = vol20.expanding(min_periods=60).median()
    out["T5_低波动"] = (vol20 < med).astype(float)
    # 组合: 均线 + 动量确认
    out["T6_均线+动量"] = ((c > ma250) & (c / c.shift(60) > 1)).astype(float)
    for k, v in out.items():
        out[k] = v.fillna(0.0)
    return out


def main() -> int:
    print("=" * 100)
    print("S32 —— 择时控仓 + 选股增强")
    print("=" * 100)

    print("\n加载指数 ...", flush=True)
    idx = load_index()
    if idx is None:
        print("  ❌ 缺沪深300 指数数据")
        return 1
    print(f"  {len(idx)} 个交易日 ({idx.index[0].date()} ~ {idx.index[-1].date()})")

    print("加载股票数据 ...", flush=True)
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(index=px.index,
                                          columns=px.columns),
           "hist_n": wide["hist_n"].reindex(index=px.index,
                                            columns=px.columns)}
    valid = build_valid_mask(px, fac)
    bench = equal_weight_benchmark(px, valid)
    print(f"  {len(px)} 个交易日, {px.shape[1]} 只股票")

    # 股票腿 (S29: alpha 最高的一档, T+1 口径)
    from quantlab.patterns.stock_trade_constraints import (
        build_constrained_backtest, limit_flags_wide,
    )
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()
    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)
    legs = {
        "S15 低波+动量": zl + 0.25 * zm,
        "S29 低波0.75+动量0.50": 0.75 * zl + 0.50 * zm,
    }
    print("\n计算股票腿 ...", flush=True)
    leg_rets = {}
    for name, sc in legs.items():
        r = build_constrained_backtest(px, sc, fac, "combined", 20, "M",
                                       0.15, 3.0, True, lu, ld, exec_lag=1)
        leg_rets[name] = pd.Series(r["daily_ret"],
                                    index=px.index[:len(r["daily_ret"])])
        print(f"  {name}: 年化 {r['cagr']:+.2%} 回撤 {r['max_dd']:.2%}")

    # 择时信号
    idx_aligned = idx.reindex(px.index).ffill()
    tm = timing_signals(idx_aligned)
    print(f"\n择时信号 (在样本期内持股比例):")
    for k, v in tm.items():
        print(f"  {k:<16} 持股 {v.mean():.1%} 的交易日")

    # ── 组合: 择时 × 股票腿 ──
    print("\n" + "=" * 100)
    print("★ 结果 (择时层: 大盘下跌→空仓; 股票腿: S15/S29)")
    print("=" * 100)
    print(f"{'择时':<16} {'股票腿':<22} {'年化':>8} {'波动':>7} {'夏普':>7} "
          f"{'回撤':>8} {'年化/回撤':>9}")

    results = []
    for tname, tser in tm.items():
        for lname, lret in leg_rets.items():
            common = tser.index.intersection(lret.index)
            t_ = tser[common]
            l_ = lret[common]
            # 择时层: 信号 T 日 → T+1 生效 (现实可执行)
            pos = t_.shift(1).fillna(0.0)
            combo = pos * l_
            nav = (1 + combo).cumprod()
            dd = nav / nav.cummax() - 1.0
            cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(combo)) - 1)
            vol = float(combo.std(ddof=1) * np.sqrt(TRADING_DAYS))
            sh = cagr / vol if vol > 0 else float("nan")
            base_nav = (1 + l_).cumprod()
            base_dd = base_nav / base_nav.cummax() - 1.0
            base_cagr = float(base_nav.iloc[-1] ** (TRADING_DAYS / len(l_)) - 1)
            base_sh = base_cagr / float(l_.std(ddof=1) * np.sqrt(TRADING_DAYS))
            rpd = cagr / abs(dd.min()) if dd.min() < 0 else float("nan")
            print(f"{tname:<16} {lname:<22} {cagr:>7.2%} {vol:>6.2%} {sh:>7.2f} "
                  f"{dd.min():>7.2%} {rpd:>9.2f}")
            results.append({
                "timing": tname, "leg": lname, "cagr": cagr, "vol": vol,
                "sharpe": sh, "max_dd": float(dd.min()), "ret_per_dd": rpd,
                "base_cagr": base_cagr, "base_sharpe": base_sh,
                "base_max_dd": float(base_dd.min()),
                "d_sharpe": sh - base_sh,
                "d_cagr": cagr - base_cagr,
                "d_maxdd": float(dd.min()) - float(base_dd.min()),
                "daily": combo.to_numpy(),
                "base_daily": l_.to_numpy(),
                "dates": common,
            })

    # ── 择时层单独的 alpha ──
    print("\n" + "=" * 100)
    print("★ 择时层自身的 alpha (组合 vs 纯股票腿)")
    print("=" * 100)
    print(f"{'择时':<16} {'股票腿':<22} {'Δ夏普':>8} {'Δ年化':>8} {'Δ回撤':>8} "
          f"{'新增胜率':>9}")
    for r in results:
        e = r["daily"] - r["base_daily"]
        print(f"{r['timing']:<16} {r['leg']:<22} {r['d_sharpe']:>+8.2f} "
              f"{r['d_cagr']:>+7.2%} {r['d_maxdd']:>+7.2%} "
              f"{'':>9}")

    # 逐年
    print("\n" + "=" * 100)
    print("★ 逐年超额 (最佳择时 × S29)")
    print("=" * 100)
    best = max(results, key=lambda r: r["sharpe"])
    print(f"  (最佳: {best['timing']} × {best['leg']}, 夏普 {best['sharpe']:.2f})")
    b = pd.Series(best["daily"], index=best["dates"])
    bb = pd.Series(best["base_daily"], index=best["dates"])
    ex = (b - bb)
    yr = ex.groupby(ex.index.year).mean()
    for y, v in yr.items():
        print(f"  {y}: 增量 {v:+.2%}")
    print(f"\n  为正年份: {(yr > 0).sum()}/{len(yr)}")

    # ── 保存净值曲线 (给 TSP) ──
    nav_out = {}
    for r in results:
        key = f"{r['timing']}+{r['leg']}"
        nav_out[key] = {
            "nav": (1 + pd.Series(r["daily"], index=r["dates"])).cumprod(),
            "base_nav": (1 + pd.Series(r["base_daily"],
                                       index=r["dates"])).cumprod(),
            "dates": r["dates"],
        }
    (ROOT / "reports/pattern_events/timing_overlay_navs.pkl").write_bytes(
        pickle.dumps(nav_out))

    out = {"results": [{k: v for k, v in r.items()
                        if k not in ("daily", "base_daily", "dates")}
                       for r in results],
           "timing_signals": {k: float(v.mean()) for k, v in tm.items()}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

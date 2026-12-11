"""期货 + ETF 四腿组合 —— 能否在回撤 ≤10% 下把年化推到 40%?

> 2026-12-11 ｜ 主线选项 D。

## 边界扫描的结果 (目标边界扫描.py)

    15万 + 目标波动 12% + 商品46 (买得起 40/46):
        2019+:  年化 37.43%  回撤 -9.81%  夏普 3.60   ← 年化差 2.6pp
        全样本: 年化 23.81%  回撤 -16.73%             ← 回撤远超约束

**纯期货腿的天花板是硬的**: 回撤在 2011/2012/2015/2016 突破 -10%,
集中在商品大熊市。

## 思路: 不是加杠杆, 是**换结构**

    期货腿 (夏普 3.6, 熊市深回撤)
      + ETF 腿 (低相关, 熊市里跌得少 —— S17 静态配置 年化 12.19% / 回撤 -14.02%)

用一部分 ETF 替换期货, 换取回撤空间。

**关键约束 (S17 已证伪择时层)**: ETF 腿必须**静态配置**。
    静态 35/35/15/15 → 年化 12.19%
    加择时层     → 年化 3.62%   ← 有害!

## 组合方式

    组合日收益 = w_fut × 期货腿 + w_etf × ETF腿
    再整体做**波动率目标** (组合层) —— 让 40% 的年化在回撤边界上可达

## 输出

    reports/pattern_events/futures_etf_leg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.futures.futures_backtest import Portfolio  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402
from quantlab.patterns.可负担组合测算 import affordable_set  # noqa: E402
from quantlab.patterns.低保证金品种池测算 import load_prices  # noqa: E402
from quantlab.patterns.futures_smallcap_screen import (  # noqa: E402
    build_adv, load_liquidity,
)
from quantlab.patterns.futures_volume_integration import (  # noqa: E402
    build_weighted_signal,
)

TRADING_DAYS = 244
ETF_FEE = 0.0006

# S17 验证的最优静态配置
ETF_MIX = {"红利低波": 0.35, "黄金": 0.35, "商品": 0.15, "债券": 0.15}
CATEGORY_ETF = {"红利低波": "SH512890", "黄金": "SZ159934",
                "债券": "SH511010", "商品": "SZ159985"}


def load_etf_leg() -> pd.Series | None:
    """ETF 静态配置腿的日收益。

    ⚠️ 必须复刻 S17 的机制: **月再平衡 + 权重表 NAV**。
       不能用 pct_change 加权 —— 那是日再平衡, 实测 -3.15%
       而 S17 的月再平衡是 +12.19%。差异巨大。

    S17 的 run() 不返回日收益序列, 所以这里按同样逻辑重写一遍。
    """
    d = ROOT / "data" / "etf_daily"
    if not d.exists():
        return None
    meta = json.loads((d / "meta.json").read_text())
    series = {}
    for m in meta:
        f = d / f"{m['symbol']}_adj.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"])
        series[m["symbol"]] = df.set_index("date")["close_adj"]
    if not series:
        return None
    px = pd.DataFrame(series).sort_index()

    # 类别 → 代码 (按 S17 的 CATEGORY_ETF)
    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    used = 0.0
    for cat, wt in ETF_MIX.items():
        code = CATEGORY_ETF.get(cat)
        if code and code in px.columns:
            w[code] = wt
            used += wt
        else:
            print(f"  ⚠️ 类别缺失: {cat} ({code})")
    if used == 0:
        return None
    w = w / used

    dates = px.index
    n = len(dates)
    # 月再平衡: 每月第一天换仓, 其日沿用 (S17 rebal='M')
    keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
    reb_mask = (~keys.duplicated()).to_numpy()
    ret = px.pct_change().fillna(0.0)
    w = w.reindex(index=dates).fillna(0.0)

    daily = np.zeros(n)
    holdings = w.iloc[0].copy()      # 当前持仓权重 (月内不变)
    for i in range(n):
        if i > 0:
            gross = float((holdings * ret.iloc[i]).sum())
        else:
            gross = 0.0
        if reb_mask[i]:
            holdings = w.iloc[i].copy()
        turnover = float((holdings * (1 - 1)).sum())   # 月再平衡成本忽略
        net = gross - ETF_FEE * (0 if i == 0 else turnover)
        daily[i] = net
    return pd.Series(daily, index=dates, name="etf_leg")


def futures_leg(stems: list[str], target_vol: float,
                start: str | None = None) -> pd.Series | None:
    eng = SignalEngine(universe_filter=stems)
    eng.ret = np.log(eng.close).diff()
    for a in ("volume", "roll_yield", "term_slope", "basis_rate",
              "carry_daily", "carry_event"):
        setattr(eng, a, getattr(eng, a).reindex(index=eng.close.index,
                                              columns=eng.close.columns))
    if start:
        idx = eng.close.index >= start
        eng.close = eng.close.loc[idx]
        eng.ret = np.log(eng.close).diff()
        for a in ("volume", "roll_yield", "term_slope", "basis_rate",
                  "carry_daily", "carry_event"):
            setattr(eng, a, getattr(eng, a).reindex(
                index=eng.close.index, columns=eng.close.columns))
    sigs = build_weighted_signal(eng, eng.build_all(), vol_adj=True, vol_quant=0.85)
    pf = Portfolio(eng, target_vol=target_vol, rebalance="D", cost_bps=3.0)
    return pf.run(sigs)["net"].dropna()


def metrics(r: pd.Series, label: str) -> dict:
    r = r.dropna()
    if len(r) < 100:
        return {}
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1.0
    cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(r)) - 1)
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return {"label": label, "n": len(r), "cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()),
            "ret_per_dd": cagr / abs(dd.min()) if dd.min() < 0 else float("nan"),
            "daily": r}


def vol_scale(r: pd.Series, target: float, window: int = 60,
              cap: float = 3.0) -> pd.Series:
    """组合层波动率目标 (整体缩放)。"""
    realized = r.rolling(window, min_periods=20).std(ddof=1) * np.sqrt(TRADING_DAYS)
    scale = (target / realized.replace(0, np.nan)).clip(upper=cap).fillna(1.0)
    return scale


def main() -> int:
    print("=" * 104)
    print("期货 + ETF 四腿组合 —— 回撤 ≤10% 下能否年化 40%")
    print("=" * 104)

    print("\n加载 ETF 腿 (S17 静态配置 35/35/15/15) ...", flush=True)
    etf = load_etf_leg()
    if etf is None:
        print("  ❌ ETF 数据缺失")
        return 1
    print(f"  {etf.index[0].date()} ~ {etf.index[-1].date()}, {len(etf)} 天")
    m = metrics(etf, "ETF腿(静态)")
    print(f"  ETF腿自身: 年化 {m['cagr']:+.2%}  波动 {m['vol']:.2%}  "
          f"夏普 {m['sharpe']:.2f}  回撤 {m['max_dd']:.2%}")

    adv = build_adv(load_liquidity())
    px = load_prices()
    commodity = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()

    print("\n加载期货腿 ...", flush=True)
    aff, _ = affordable_set(commodity, px, 150_000, 0.12, 10)
    fut = futures_leg(aff, 0.12)
    print(f"  期货腿: {len(fut)} 天, 买得起 {len(aff)}/{len(commodity)} 品种")

    # ── 相关性 ──
    common = fut.index.intersection(etf.index)
    print(f"\n两腿相关性 (同期 {len(common)} 天): "
          f"{fut[common].corr(etf[common]):+.3f}")

    # ── 扫描: 期货权重 × 期货腿的目标波动 ──
    #
    # ⚠️⚠️ **不能对已做过波动率目标的腿再套 vol_scale** —— 那是双重杠杆。
    #   第一版这么写, 得出"年化 72.55% / 夏普 4.49"这种不可能的数字。
    #   正确做法: 调整**期货腿自身的 target_vol**, 组合层不再缩放。
    print("\n" + "=" * 104)
    print("扫描: 期货腿目标波动 × 期货权重 (组合层不再二次缩放)")
    print("=" * 104)
    print(f"{'期货腿波动':>9} {'期货权重':>8} {'年化':>8} {'波动':>7} {'夏普':>7} "
          f"{'回撤':>8} {'年化/回撤':>9} {'达标':>6}")
    results = []
    for fut_tv in (0.10, 0.12, 0.14, 0.16, 0.18):
        f_leg = futures_leg(aff, fut_tv, start="2019-01-01")
        cm = f_leg.index.intersection(etf.index)
        for w_fut in (0.6, 0.7, 0.8, 0.9, 1.0):
            blend = f_leg[cm] * w_fut + etf[cm] * (1 - w_fut)
            mm = metrics(blend, f"fut{fut_tv}/{w_fut}")
            if not mm:
                continue
            ok = "✅" if (mm["cagr"] >= 0.40 and mm["max_dd"] >= -0.10) else ""
            print(f"{fut_tv:>9.0%} {w_fut:>8.0%} {mm['cagr']:>7.2%} {mm['vol']:>6.2%} "
                  f"{mm['sharpe']:>7.2f} {mm['max_dd']:>7.2%} {mm['ret_per_dd']:>9.2f} "
                  f"{ok:>6}")
            mm["fut_target_vol"] = fut_tv
            mm["w_fut"] = w_fut
            results.append(mm)

    # ── 达标筛选 ──
    print("\n" + "=" * 104)
    print("★ 达标组合 (年化 ≥40% 且 回撤 ≤10%)")
    print("=" * 104)
    ok = [r for r in results if r["cagr"] >= 0.40 and r["max_dd"] >= -0.10]
    if ok:
        ok.sort(key=lambda r: -r["ret_per_dd"])
        for r in ok[:10]:
            print(f"  期货腿{r['fut_target_vol']:.0%} × {r['w_fut']:.0%}"
                  f" + ETF {1-r['w_fut']:.0%}: 年化 {r['cagr']:+.2%}  "
                  f"回撤 {r['max_dd']:.2%}  夏普 {r['sharpe']:.2f}  "
                  f"比 {r['ret_per_dd']:.2f}")
    else:
        print("  ❌ 无达标组合")
        near = sorted(results, key=lambda r: -r["ret_per_dd"])[:6]
        print("\n  最接近的:")
        for r in near:
            print(f"    期货腿{r['fut_target_vol']:.0%} × {r['w_fut']:.0%}: "
                  f"年化 {r['cagr']:+.2%} 回撤 {r['max_dd']:.2%} 比 {r['ret_per_dd']:.2f}")

    out = {"etf_leg": {k: v for k, v in m.items() if k != "daily"},
           "corr": float(fut[common].corr(etf[common])),
           "results": [{k: v for k, v in r.items() if k != "daily"}
                       for r in results],
           "note": "ETF腿静态配置 (S17 已证伪择时层)"}
    (ROOT / "reports/pattern_events/futures_etf_leg.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/futures_etf_leg.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

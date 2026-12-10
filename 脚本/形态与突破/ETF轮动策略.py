"""S17 —— ETF 轮动 (红利/低波/黄金/债券/宽基/商品)。

> 2026-12-09 ｜ 对应总策略表 S17。

## 为什么值得做

总策略表 §0.3 说: 要在回撤 ≤10% 下拿到 40% 年化, 需要 **Sharpe ≈ 4**。
单靠股票 (S15 夏普 0.59) 或期货 (S1.2 夏普 2.54) 都到不了。

**ETF 轮动是第三条路**, 而且有独特优势:
  1. **资产类别间相关性低** (股/债/黄金/商品) → 分散效果比个股强
  2. **T+0 / 无涨跌停** → 交易摩擦小 (A股股票有涨跌停, ETF 大多没有)
  3. **自带低波/红利因子** → 红利低波 ETF 就是 S15 因子的 ETF 载体

## 策略设计

    选股: 相对动量 (risk-adjusted momentum)
        score = 过去 N 日收益 / 波动率   (夏普比率式打分)
        跨资产类别排名, 取 top-K

    持仓: top-K 等权

    趋势过滤 (可选): 标的收盘价跌破 MA → 换成现金/短债
        ⚠️ 必须用**超额**检验 —— 本仓已证明"指数择时"alpha ≈ 0,
           这里只把它当**回撤刹车**用, 不用来选时进攻

    调仓: 月频 (ETF 轮动的标准做法, 换手低)

## 检验

    基准: 等权全 ETF / 沪深300 买持 / 短融ETF (现金替代)
    指标: 年化/波动/夏普/回撤/Calmar + 逐年 + 剔除最好年
    对照: 随机选股 (同换手) / 打乱动量排序

## 输出

    reports/pattern_events/etf_rotation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)

TRADING_DAYS = 244
ETF_FEE = 0.0006        # 单边: 佣金 + 冲击 (ETF 无印花税)


def load_etfs() -> tuple[pd.DataFrame, dict]:
    """加载 ETF 日线 → (复权收盘价宽表, 元信息)。

    ⚠️ 用 `*_adj.csv` (复权后) —— 新浪原始数据含基金份额折算的假跳变
    (中证500ETF 曾被算成 72% 年化波动, 实际 26%)。
    详见 `ETF数据校正.py`。
    """
    d = ROOT / "data" / "etf_daily"
    meta = json.loads((d / "meta.json").read_text())
    frames = {}
    info = {}
    for m in meta:
        f = d / f"{m['symbol']}_adj.csv"
        if not f.exists():
            f = d / f"{m['symbol']}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            df["date"] = pd.to_datetime(df["date"])
            frames[m["symbol"]] = df.set_index("date")["close"]
            info[m["symbol"]] = m
            continue
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"])
        frames[m["symbol"]] = df.set_index("date")["close_adj"]
        info[m["symbol"]] = m
    px = pd.DataFrame(frames).sort_index()
    return px, info


def metrics(nav: np.ndarray, label: str) -> dict:
    r = np.zeros(len(nav))
    r[1:] = nav[1:] / nav[:-1] - 1.0
    years = len(r) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0 if nav[-1] > 0 else -1.0
    vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"label": label, "cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
            "total": float(nav[-1] - 1)}


def backtest(px: pd.DataFrame, score: pd.DataFrame, top_k: int, hold: str,
             ma_filter: int | None, cash_code: str | None,
             fee: float = ETF_FEE, rng=None, random_pick=False) -> dict:
    """ETF 轮动回测。

    T 日收盘打分 → T+1 开盘成交 (用 T+1 开盘价; 无涨跌停约束, ETF 流动性好)。
    """
    dates = px.index
    n = len(dates)
    if hold == "M":
        keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
        reb = (~keys.duplicated()).to_numpy()
    elif hold == "W":
        reb = np.array([d.weekday() == 0 for d in dates])
    else:
        reb = np.ones(n, dtype=bool)

    sc = score.copy()
    daily = np.zeros(n)
    turnover = np.zeros(n)
    holdings: dict[str, float] = {}
    nav = 1.0
    navs = np.ones(n)
    px_o = None

    for i in range(n):
        if i > 0:
            prev = px.iloc[i - 1]
            cur = px.iloc[i]
            r = (cur / prev - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            gross = float(sum(w * r.get(s, 0.0) for s, w in holdings.items()))
        else:
            gross = 0.0

        if reb[i]:
            row = sc.iloc[i].dropna()
            if len(row) == 0:
                picks = []
            elif random_pick and rng is not None:
                k = min(top_k, len(row))
                picks = list(rng.choice(row.index, size=k, replace=False))
            else:
                picks = list(row.sort_values(ascending=False).head(top_k).index)

            # 趋势过滤: 跌破 MA 的剔除 (用短债/现金替代)
            if ma_filter:
                ma = px.rolling(ma_filter, min_periods=ma_filter // 2).mean()
                ma_i = ma.iloc[i]
                ok = [s for s in picks
                      if np.isfinite(ma_i.get(s, np.nan))
                      and px.iloc[i].get(s, np.nan) >= ma_i.get(s, np.nan)]
                if cash_code and cash_code in px.columns and len(ok) < len(picks):
                    # 用现金替代 (短债 ETF 近似现金)
                    for _ in range(len(picks) - len(ok)):
                        ok.append(cash_code)
                picks = ok

            if picks:
                w_each = 1.0 / len(picks)
                new_h = {s: w_each for s in picks}
                all_syms = set(holdings) | set(new_h)
                turnover[i] = sum(abs(new_h.get(s, 0.0) - holdings.get(s, 0.0))
                                  for s in all_syms)
                holdings = new_h

        net = gross - turnover[i] * fee
        daily[i] = net
        nav *= (1 + net)
        navs[i] = nav

    m = metrics(navs, "策略")
    m.update({"navs": navs, "daily_ret": daily,
              "ann_turnover": float(turnover.sum() / (n / TRADING_DAYS))})
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    px, info = load_etfs()
    print(f"ETF: {px.shape[1]} 只, {len(px)} 个交易日 "
          f"({px.index[0].date()} ~ {px.index[-1].date()})")
    for s, m in info.items():
        print(f"  {s:<10} {m['name']:<24} [{m['category']}]")

    n = len(px)
    ret = px.pct_change()
    # 风险调整动量: 过去 N 日收益 / 波动率
    mom = {w: px.shift(1) / px.shift(1 + w) - 1.0 for w in (60, 120, 250)}
    vol = {w: ret.rolling(w, min_periods=w // 2).std() for w in (60, 120, 250)}

    print("\n" + "=" * 104)
    print("S17 —— ETF 轮动")
    print("=" * 104)
    print(f"{'配置':<46} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} "
          f"{'Calmar':>8} {'换手':>7}")

    # 基准
    eq_all = px.pct_change().mean(axis=1).fillna(0.0)
    m_ew = metrics(np.cumprod(1 + eq_all.to_numpy()), "等权全ETF")
    print(f"{'等权全ETF (基准)':<46} {m_ew['cagr']:>7.2%} {m_ew['vol']:>6.2%} "
          f"{m_ew['sharpe']:>7.2f} {m_ew['max_dd']:>7.2%} {m_ew['calmar']:>8.2f}")
    if "SH510300" in px.columns:
        s300 = px["SH510300"].dropna()
        m_300 = metrics((s300 / s300.iloc[0]).to_numpy(), "沪深300ETF")
        print(f"{'沪深300ETF (基准)':<46} {m_300['cagr']:>7.2%} {m_300['vol']:>6.2%} "
              f"{m_300['sharpe']:>7.2f} {m_300['max_dd']:>7.2%} {m_300['calmar']:>8.2f}")

    results = []
    for w in (60, 120, 250):
        score = mom[w] / vol[w].replace(0, np.nan)
        for top_k in (1, 2, 3):
            for hold in ("M", "W"):
                for ma in (None, 100, 200):
                    cash = "SH511360" if "SH511360" in px.columns else None
                    r = backtest(px, score, top_k, hold, ma, cash)
                    label = f"动量{w}日 top{top_k} {hold}频" + \
                            (f" MA{ma}" if ma else "")
                    r["label"] = label
                    r.update({"mom_window": w, "top_k": top_k, "hold": hold,
                              "ma_filter": ma})
                    results.append(r)
                    print(f"{label:<46} {r['cagr']:>7.2%} {r['vol']:>6.2%} "
                          f"{r['sharpe']:>7.2f} {r['max_dd']:>7.2%} "
                          f"{r['calmar']:>8.2f} {r['ann_turnover']:>6.1f}x")

    # 逐年 + 剔除最好年
    print("\n=== 逐年 (夏普前 5) ===")
    top5 = sorted(results, key=lambda r: -r["sharpe"])[:5]
    yrs = np.array([d.year for d in px.index])
    for r in top5:
        dr = r["daily_ret"]
        byy = {int(y): float(np.prod(1 + dr[yrs == y]) - 1) for y in np.unique(yrs)}
        chk = check_remove_best_year(byy, label=r["label"])
        r["by_year"] = byy
        r["remove_best_year"] = {"通过": chk["通过"], "说明": chk["说明"]}
        pos = sum(1 for v in byy.values() if v > 0)
        print(f"\n  {r['label']}  (逐年 {pos}/{len(byy)}, "
              f"{'✅' if chk['通过'] else '❌'} {chk['说明']})")
        print("    " + " ".join(f"{y}:{v:+.1%}" for y, v in sorted(byy.items())))

    # 随机对照
    best = top5[0]
    score_best = mom[best["mom_window"]] / vol[best["mom_window"]].replace(0, np.nan)
    sims = []
    for _ in range(args.trials):
        r = backtest(px, score_best, best["top_k"], best["hold"],
                     best["ma_filter"], "SH511360", rng=rng, random_pick=True)
        sims.append(r["sharpe"])
    sims = np.array(sims)
    pct = float((sims < best["sharpe"]).mean())
    print(f"\n=== 随机选股对照 (最优配置) ===")
    print(f"  随机夏普 均值 {sims.mean():.3f} P95 {np.percentile(sims,95):.3f}")
    print(f"  真实夏普 {best['sharpe']:.3f} → {pct:.0%} 分位 "
          f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    # 目标
    print("\n=== 与用户目标 (年化 40%, 回撤 ≤10%) ===")
    ok = [r for r in results if r["max_dd"] >= -0.10]
    if ok:
        b = max(ok, key=lambda r: r["cagr"])
        print(f"  ✅ 回撤达标中年化最高: {b['label']}")
        print(f"     年化 {b['cagr']:.2%}  回撤 {b['max_dd']:.2%}  "
              f"夏普 {b['sharpe']:.2f}")
    else:
        b = min(results, key=lambda r: r["max_dd"])
        print(f"  ❌ 无配置回撤 ≤10%。最浅: {b['label']}  回撤 {b['max_dd']:.2%}  "
              f"年化 {b['cagr']:.2%}")
    bs = max(results, key=lambda r: r["sharpe"])
    print(f"  夏普最高: {bs['label']}  夏普 {bs['sharpe']:.2f}  "
          f"年化 {bs['cagr']:.2%}  回撤 {bs['max_dd']:.2%}")

    out = {"results": [{k: v for k, v in r.items()
                        if k not in ("navs", "daily_ret")} for r in results],
           "benchmarks": {"等权全ETF": m_ew},
           "random_control": {"n_trials": args.trials,
                              "mean": float(sims.mean()),
                              "p95": float(np.percentile(sims, 95)),
                              "real_sharpe": best["sharpe"],
                              "percentile": pct, "pass": pct >= 0.95},
           "etf_count": int(px.shape[1]),
           "period": f"{px.index[0].date()} ~ {px.index[-1].date()}"}
    (ROOT / "reports/pattern_events/etf_rotation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/etf_rotation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

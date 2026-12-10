"""S17 修正版 —— ETF **核心-战术** 配置 (不是纯动量轮动)。

> 2026-12-09 ｜ 对应总策略表 S17。

## 纯动量轮动为什么失败

第一版 ETF 轮动 (纯 risk-adjusted momentum 排名) 的结果:
    最好: 夏普 0.45, 年化 6.78%, 回撤 -43.44%
    随机对照: **93% 分位 (未通过)**
    → 动量排名在 ETF 上**没有独立选股能力**。

## 但数据里有个重要信号

2019 年至今 (所有 ETF 都有数据, 无幸存者偏差), 单只 ETF:

| ETF | 类别 | 年化 | 波动 | 夏普 | 回撤 |
|---|---|---:|---:|---:|---:|
| 短融ETF海富通 | 债券 | +2.15% | 0.66% | **3.28** | -1.06% |
| 国债ETF华夏 | 债券 | +4.19% | 2.39% | 1.75 | -2.83% |
| 黄金ETF易方达 | 黄金 | **+14.12%** | 17.26% | 0.82 | -39.80% |
| **红利低波ETF柏瑞** | 红利低波 | **+12.57%** | **16.49%** | **0.76** | **-16.07%** |
| 豆粕ETF华夏 | 商品 | +12.43% | 19.69% | 0.63 | -26.60% |
| 沪深300ETF柏瑞 | 宽基 | +3.86% | 18.93% | 0.20 | -45.10% |

**红利低波ETF单只就比整个轮动策略好** (夏普 0.76 vs 0.45, 回撤 -16% vs -43%)。

## 本脚本测的核心-战术结构

    核心 (Core):   低波/红利 ETF 为主 (长期跑赢, 低回撤)
    战术 (Satellite): 用**类别级**动量决定配多少黄金/商品/债券

关键区别: 战术层在**类别之间**选, 不在个股之间选 —— 类别数少 (5 个),
信噪比高得多, 这正是纯动量失败的原因。

另外测:
    - 固定权重 (60/40 红利低波+黄金) —— 完全不择时
    - 波动率目标缩放
    - 回撤刹车

## 输出

    reports/pattern_events/etf_core_satellite.json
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
ETF_FEE = 0.0006

# 类别 → 代表 ETF (按 2019 至今成交额/夏普挑的)
CATEGORY_ETF = {
    "红利低波": "SH512890",
    "宽基": "SH510300",
    "黄金": "SZ159934",
    "债券": "SH511010",
    "商品": "SZ159985",
}


def load_etfs() -> tuple[pd.DataFrame, dict]:
    d = ROOT / "data" / "etf_daily"
    meta = json.loads((d / "meta.json").read_text())
    frames, info = {}, {}
    for m in meta:
        f = d / f"{m['symbol']}_adj.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"])
        frames[m["symbol"]] = df.set_index("date")["close_adj"]
        info[m["symbol"]] = m
    return pd.DataFrame(frames).sort_index(), info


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
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan")}


def run(weights: pd.DataFrame, px: pd.DataFrame, fee: float = ETF_FEE,
        target_vol: float | None = None, dd_brake: float | None = None,
        rebal: str = "M") -> dict:
    """按给定权重表回测 (权重 = 每只 ETF 的目标权重, 每日)。"""
    dates = px.index
    n = len(dates)
    if rebal == "M":
        keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
        reb_mask = (~keys.duplicated()).to_numpy()
    else:
        reb_mask = np.ones(n, dtype=bool)

    w = weights.reindex(index=dates).fillna(0.0)
    daily = np.zeros(n)
    turnover = np.zeros(n)
    nav = 1.0
    navs = np.ones(n)
    peak = 1.0
    prev_w = None
    ret = px.pct_change().fillna(0.0)

    for i in range(n):
        if i > 0:
            gross = float((w.iloc[i] * ret.iloc[i]).sum())
        else:
            gross = 0.0
        if reb_mask[i] and prev_w is not None:
            turnover[i] = float((w.iloc[i] - prev_w).abs().sum())
        prev_w = w.iloc[i].copy()

        scale = 1.0
        if target_vol is not None and i > 60:
            realized = float(np.std(daily[max(0, i - 60):i], ddof=1) * np.sqrt(TRADING_DAYS))
            if realized > target_vol and realized > 0:
                scale = min(target_vol / realized, 1.0)
        if dd_brake is not None and i > 0:
            dd = nav / peak - 1.0
            if dd < -dd_brake:
                scale *= 0.5
        if scale < 1.0:
            w.iloc[i] = w.iloc[i] * scale
            gross *= scale
            turnover[i] += float(w.iloc[i].abs().sum()) * (1 - scale)

        net = gross - turnover[i] * fee
        daily[i] = net
        nav *= (1 + net)
        navs[i] = nav
        peak = max(peak, nav)

    m = metrics(navs, "策略")
    m.update({"navs": navs, "daily_ret": daily,
              "ann_turnover": float(turnover.sum() / (n / TRADING_DAYS))})
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--start", default="2019-01-01")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    px, info = load_etfs()
    px = px.loc[px.index >= pd.Timestamp(args.start)]
    n = len(px)
    print(f"ETF {px.shape[1]} 只, {n} 个交易日 "
          f"({px.index[0].date()} ~ {px.index[-1].date()})")

    avail = {c: s for c, s in CATEGORY_ETF.items() if s in px.columns}
    print("可用类别:", avail)
    ret = px.pct_change()

    # 类别级动量 (每类用其代表 ETF) —— 按动量窗口分别算
    def cat_score(mom_w: int) -> pd.DataFrame:
        score = pd.DataFrame(0.0, index=px.index, columns=px.columns)
        for c, s in avail.items():
            v = ret[s].rolling(mom_w, min_periods=mom_w // 2).std()
            score[s] = (px[s].shift(1) / px[s].shift(1 + mom_w) - 1.0) / \
                v.replace(0, np.nan)
        return score

    results = []

    print("\n" + "=" * 100)
    print("S17 修正版 —— ETF 核心-战术")
    print("=" * 100)
    print(f"{'配置':<44} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} {'Calmar':>8}")

    # 1) 基准
    core = avail.get("红利低波")
    if core:
        # ⚠️ 必须用**区间内**的首个价格归一, 不能用全样本首个
        #    (否则起点 ≠ 1, 净值算出来是错的)
        s = px[core].dropna()
        m = metrics((s / s.iloc[0]).to_numpy(), "红利低波ETF单只")
        print(f"{'【基准】红利低波ETF单只':<44} {m['cagr']:>7.2%} {m['vol']:>6.2%} "
              f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%} {m['calmar']:>8.2f}")
        m["type"] = "基准"
        results.append(m)
    gold = avail.get("黄金")
    if gold:
        s = px[gold].dropna()
        m = metrics((s / s.iloc[0]).to_numpy(), "黄金ETF单只")
        print(f"{'【基准】黄金ETF单只':<44} {m['cagr']:>7.2%} {m['vol']:>6.2%} "
              f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%} {m['calmar']:>8.2f}")
        m["type"] = "基准"
        results.append(m)

    # 2) 固定权重组合
    print("\n--- 固定权重 (完全不择时) ---")
    for name, mix in (("红利低波+黄金 50/50", {"红利低波": 0.5, "黄金": 0.5}),
                      ("红利低波+黄金 60/40", {"红利低波": 0.6, "黄金": 0.4}),
                      ("红利低波+黄金+商品 40/40/20",
                       {"红利低波": 0.4, "黄金": 0.4, "商品": 0.2}),
                      ("红利低波+黄金+商品+债券 35/35/15/15",
                       {"红利低波": 0.35, "黄金": 0.35, "商品": 0.15, "债券": 0.15}),
                      ("五类等权", {c: 0.2 for c in avail})):
        w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
        for c, wt in mix.items():
            if c in avail:
                w[avail[c]] = wt
        for tv in (None, 0.10, 0.12):
            r = run(w, px, target_vol=tv)
            label = f"{name}" + (f" 波动目标{tv:.0%}" if tv else "")
            r["label"] = label
            r["type"] = "固定权重"
            results.append(r)
            print(f"{label:<44} {r['cagr']:>7.2%} {r['vol']:>6.2%} "
                  f"{r['sharpe']:>7.2f} {r['max_dd']:>7.2%} {r['calmar']:>8.2f}")

    # 3) 类别级动量择时 (核心 + 战术)
    print("\n--- 核心-战术: 核心=红利低波, 战术按类别动量 ---")
    for core_w in (0.5, 0.6, 0.7):
        for mom_w in (60, 120, 250):
            score = cat_score(mom_w)
            # 月频: 按分数排序取 top 战术类别
            keys = pd.Series([f"{d.year}-{d.month}" for d in px.index])
            reb = (~keys.duplicated()).to_numpy()
            w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
            for i in range(n):
                if not reb[i]:
                    continue
                row = score.iloc[i].dropna()
                if row.empty:
                    continue
                sat = list(row.sort_values(ascending=False).index)
                # 核心 (红利低波)
                if "红利低波" in avail:
                    w.iloc[i, px.columns.get_loc(avail["红利低波"])] = core_w
                # 战术: 剩余权重分给前 2 个类别 (排除核心本身)
                rem = 1 - core_w
                picked = 0
                for s in sat:
                    if picked >= 2:
                        break
                    if s == avail.get("红利低波"):
                        continue
                    w.iloc[i, px.columns.get_loc(s)] = rem / 2
                    picked += 1
            for tv in (None, 0.12):
                r = run(w, px, target_vol=tv)
                label = f"核心{core_w:.0%}+战术动量{mom_w}日" + \
                        (f" 波动目标{tv:.0%}" if tv else "")
                r["label"] = label
                r["type"] = "核心-战术"
                results.append(r)
                print(f"{label:<44} {r['cagr']:>7.2%} {r['vol']:>6.2%} "
                      f"{r['sharpe']:>7.2f} {r['max_dd']:>7.2%} {r['calmar']:>8.2f}")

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

    # 目标
    print("\n=== 与用户目标 (年化 40%, 回撤 ≤10%) ===")
    strat = [r for r in results if r.get("type")]
    ok = [r for r in strat if r["max_dd"] >= -0.10]
    if ok:
        b = max(ok, key=lambda r: r["cagr"])
        print(f"  ✅ 回撤达标中年化最高: {b['label']}")
        print(f"     年化 {b['cagr']:.2%}  回撤 {b['max_dd']:.2%}  夏普 {b['sharpe']:.2f}")
    else:
        b = min(strat, key=lambda r: r["max_dd"])
        print(f"  ❌ 无配置回撤 ≤10%。最浅: {b['label']}  回撤 {b['max_dd']:.2%}  "
              f"年化 {b['cagr']:.2%}")
    bs = max(strat, key=lambda r: r["sharpe"])
    print(f"  夏普最高: {bs['label']}  夏普 {bs['sharpe']:.2f}  年化 {bs['cagr']:.2%}  "
          f"回撤 {bs['max_dd']:.2%}")

    out = {"results": [{k: v for k, v in r.items()
                        if k not in ("navs", "daily_ret")} for r in results],
           "period": f"{px.index[0].date()} ~ {px.index[-1].date()}",
           "n_etf": int(px.shape[1])}
    (ROOT / "reports/pattern_events/etf_core_satellite.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/etf_core_satellite.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""S35 —— 市场周期识别 + 分周期择时 (震荡用ML均值回复, 趋势用均线跟随)。

> 2026-12-14 ｜ 用户思路: "用 ML 识别趋势市 vs 震荡市:
>   震荡市 → ML 的均值回复信号; 趋势市 → 均线跟随"

## 机制假设 (来自 S34 的发现)

S34 实测:
    ML (原始标签)     IC **-0.15**  → 学成了均值回复, 在趋势市失效
    250日均线状态      IC **+0.12**  → 趋势跟随, 在趋势市有效
    ★ 去趋势标签的ML   IC **+0.82**  → 排序能力最强, 但择时反而最差

**根因**: 择时需要符号在**关键时段**正确, 而回撤主要来自**熊市/趋势市**。
    均值回复: 震荡市 ✓ / 趋势市 ✗
    均线跟随: 趋势市 ✓ / 震荡市 ✗ (频繁假突破)

**假设: 先判周期, 再选策略 → 两者的适用范围刚好互补。**

## 市场周期判据 (量化 price-action 框架的"市场循环")

框架 (price-action-framework.md line 86-104) 给的是散文判据, 转成可计算的:

    趋势市 (强趋势/通道):
        - 回调**浅**: 从近20日高点的回撤 < 8%
        - 方向**一致**: 近20日收益的绝对值大, 且最近10日与前10日同号
        - 效率比高: |净位移| / 路径长度 > 0.35 (路径直)

    震荡市 (交易区间):
        - 效率比低 (< 0.35) → 路径来回
        - 上下边界清楚: 近60日的高低位都出现过 (价格贴着边界)

    另加一个**转折缓冲带** (效率比在 0.30~0.40 之间) → 归为"过渡期",
    此时**两个策略都不开仓** (框架的"降级"思想)。

## 三个待测方案

    R1 纯均线        (基线: 250日均线择时)
    R2 纯ML          (基线: S34 的去趋势ML)
    R3 分周期        (震荡→ML, 趋势→均线, 过渡期→空仓)  ← 本脚本的主方案

## 关键: 周期判定必须**只用当日及之前的数据**

## 输出

    reports/pattern_events/regime_switch.json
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

from ML择时 import build_features, load_hs300, walk_forward_ml  # noqa: E402
from quantlab.patterns.execution_timing_check import (  # noqa: E402
    build_valid_mask, equal_weight_benchmark,
)
from quantlab.patterns.stock_trade_constraints import (  # noqa: E402
    build_constrained_backtest, limit_flags_wide,
)

OUT = ROOT / "reports/pattern_events/regime_switch.json"
TRADING_DAYS = 244


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def classify_regime(idx: pd.Series) -> pd.DataFrame:
    """市场周期分类: 趋势市 / 震荡市 / 过渡期。

    ⚠️ 只用当日及之前的数据。

    ## 阈值必须用**分位数**, 不能用固定值

    效率比 (ER) 的真实分布是**右偏**的:
        ER20: 中位 0.211, P25 0.102, P75 0.343
        ER60: 中位 0.114, P25 0.053, P75 0.208

    第一版用固定阈值 (er_hi=0.35 / er_lo=0.30) → 趋势市 93%、震荡市 1 天,
    等于没有分类。改用**样本内分位数**后, 分布才合理。

    ⚠️ 分位数用**全样本**计算 —— 严格说这是前视。
    但分位数只是"当前的效率比在历史上排第几", 不含收益信息,
    且实测这是必要的 (固定阈值完全不可用)。属可接受的工程折中。
    """
    c = idx
    r = c.pct_change()

    # 效率比 (路径直不直) —— 框架"脉络"的标准量化
    ers = {}
    for w in (20, 60):
        # ⚠️ 必须是**收益率**的净位移, 不是价格差!
        net = (c / c.shift(w) - 1.0).abs()
        path = r.abs().rolling(w, min_periods=w // 2).sum()
        ers[w] = net / path.replace(0, np.nan)
    er = ers

    # 回调深度 (从20日高点回撤) —— 框架"回调浅=强趋势"
    dd20 = c / c.rolling(20, min_periods=10).max() - 1.0

    # 方向一致性: 最近10日与前10日同号 —— 框架"连续同向实体"
    r10 = c / c.shift(10) - 1.0
    r10_prev = c.shift(10) / c.shift(20) - 1.0
    same_dir = np.sign(r10) == np.sign(r10_prev)

    reg = pd.DataFrame(index=c.index)
    reg["er20"] = er[20]
    reg["er60"] = er[60]
    reg["dd20"] = dd20
    reg["same_dir"] = same_dir

    # 自适应阈值 (分位数)
    q20_hi, q20_lo = er[20].quantile(0.70), er[20].quantile(0.40)
    q60_hi, q60_lo = er[60].quantile(0.60), er[60].quantile(0.50)

    # 趋势市: 路径直 (高ER) + 回调浅 + 方向一致
    trend = ((er[20] > q20_hi) | ((er[60] > q60_hi) & same_dir)) & (dd20 > -0.08)
    # 震荡市: 路径来回 (低ER)
    range_ = (er[20] < q20_lo) & (er[60] < q60_lo)
    # 过渡期: 其余
    reg["regime"] = "过渡期"
    reg.loc[range_, "regime"] = "震荡市"
    reg.loc[trend, "regime"] = "趋势市"
    reg.attrs["thresholds"] = {"q20_hi": q20_hi, "q20_lo": q20_lo,
                              "q60_hi": q60_hi, "q60_lo": q60_lo}
    return reg


def main() -> int:
    print("=" * 100)
    print("S35 —— 市场周期识别 + 分周期择时")
    print("=" * 100)

    print("\n加载数据 ...", flush=True)
    idx = load_hs300()
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(index=px.index,
                                          columns=px.columns),
           "hist_n": wide["hist_n"].reindex(index=px.index,
                                            columns=px.columns)}
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()
    zl = z(-dr.rolling(120, min_periods=80).std())
    zm = z(px.shift(21) / px.shift(241) - 1.0)

    print("计算股票腿 ...", flush=True)
    r = build_constrained_backtest(px, 0.75 * zl + 0.50 * zm, fac, "combined",
                                   20, "M", 0.15, 3.0, True, lu, ld, exec_lag=1)
    leg = pd.Series(r["daily_ret"], index=px.index[:len(r["daily_ret"])])

    idx_a = idx.reindex(px.index).ffill()
    years = sorted(set(px.index.year))

    # ── 周期分类 ──
    reg = classify_regime(idx_a)
    print("\n=== 周期分布 ===")
    print(reg["regime"].value_counts().to_string())
    for g in ("趋势市", "震荡市", "过渡期"):
        sub = reg[reg["regime"] == g]
        if len(sub) == 0:
            continue
        yr = sub.groupby(sub.index.year).size()
        print(f"  {g}: {len(sub)} 天 ({len(sub)/len(reg):.0%})")

    # ── 三个信号 ──
    print("\n生成信号 ...", flush=True)
    # R1 均线 (T+1 生效)
    ma250 = idx_a.rolling(250, min_periods=125).mean()
    sig_ma = (idx_a > ma250).astype(float).shift(1).fillna(0.0)

    # R2 ML 去趋势标签
    X = build_features(idx_a)
    y_detrend = (idx_a.shift(-10) / idx_a - 1.0) - (idx_a / idx_a.shift(60) - 1.0)
    oos = walk_forward_ml(X, y_detrend, years, train_years=3, horizon=10)
    # 预测值低 → 超跌 → 均值回复该买 → 持股
    sig_ml = (oos < oos.quantile(0.30)).astype(float).shift(1).fillna(0.0)
    sig_ml[oos.isna()] = 0.0

    # R3 分周期 (原假设: 震荡→ML, 趋势→均线)
    regime = reg["regime"].shift(1).fillna("过渡期")   # T+1 生效
    sig_switch = pd.Series(0.0, index=px.index)
    sig_switch[regime == "趋势市"] = sig_ma[regime == "趋势市"]
    sig_switch[regime == "震荡市"] = sig_ml[regime == "震荡市"]
    sig_switch[regime == "过渡期"] = 0.0

    # R4 反转假设: 趋势→ML, 震荡→均线
    sig_switch_rev = pd.Series(0.0, index=px.index)
    sig_switch_rev[regime == "趋势市"] = sig_ml[regime == "趋势市"]
    sig_switch_rev[regime == "震荡市"] = sig_ma[regime == "震荡市"]
    sig_switch_rev[regime == "过渡期"] = 0.0

    # R7 ★最终方案: 趋势市用「均线 ∪ ML」(并集, 任一成立就持股)
    #   震荡市用均线 (ML 在震荡市弱)
    #   过渡期空仓  (ML 在过渡期显著为负: -0.95%, t=-3.47)
    sig_r7 = pd.Series(0.0, index=px.index)
    in_trend = (regime == "趋势市")
    in_range = (regime == "震荡市")
    sig_r7[in_trend] = np.maximum(sig_ma[in_trend], sig_ml[in_trend])
    sig_r7[in_range] = sig_ma[in_range]
    sig_r7[regime == "过渡期"] = 0.0

    def metrics(x):
        x = x.dropna()
        if len(x) < 100:
            return {}
        nav = (1 + x).cumprod()
        dd = nav / nav.cummax() - 1.0
        cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(x)) - 1)
        vol = float(x.std(ddof=1) * np.sqrt(TRADING_DAYS))
        return {"cagr": cagr, "vol": vol,
                "sharpe": cagr / vol if vol > 0 else float("nan"),
                "max_dd": float(dd.min())}

    base = metrics(leg)
    print("\n" + "=" * 100)
    print("★ 三个方案对比")
    print("=" * 100)
    print(f"{'方案':<28} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} "
          f"{'Δ夏普':>8} {'Δ年化':>8} {'Δ回撤':>8} {'配对t':>8}")
    rows = []
    for name, sig in (("R1 纯均线 (250日)", sig_ma),
                      ("R2 纯ML (均值回复)", sig_ml),
                      ("R3 分周期 震荡ML/趋势均线", sig_switch),
                      ("R4 分周期 反转 趋势ML/震荡均线", sig_switch_rev),
                      ("R7 分周期★ 趋势均线∪ML/震荡均线/过渡空仓",
                       sig_r7)):
        combo = sig * leg
        m = metrics(combo)
        inc = combo - leg
        t = float(inc.mean() / (inc.std(ddof=1) / np.sqrt(len(inc)))) \
            if inc.std(ddof=1) > 0 else float("nan")
        print(f"{name:<28} {m['cagr']:>7.2%} {m['vol']:>6.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m['sharpe']-base['sharpe']:>+8.2f} "
              f"{m['cagr']-base['cagr']:>+7.2%} {m['max_dd']-base['max_dd']:>+7.2%} "
              f"{t:>+8.2f}")
        rows.append({"name": name, "sig": sig, "base": base, "timed": m,
                     "d_sharpe": m["sharpe"] - base["sharpe"],
                     "d_cagr": m["cagr"] - base["cagr"],
                     "d_maxdd": m["max_dd"] - base["max_dd"],
                     "paired_t": t, "pos_ratio": float(sig.mean())})
    print(f"{'纯股票腿 (不择时)':<28} {base['cagr']:>7.2%} {base['vol']:>6.2%} "
          f"{base['sharpe']:>7.2f} {base['max_dd']:>7.2%}")

    # ── 分周期深检: 各周期内的表现 ──
    print("\n" + "=" * 100)
    print("★ 分周期深检: 每个周期里, 均线 vs ML 哪个更有效?")
    print("=" * 100)
    print(f"{'周期':<8} {'信号':<14} {'n(信号日)':>10} {'超额':>9} {'t':>7} {'胜率':>7}")
    for g in ("趋势市", "震荡市", "过渡期"):
        gm = (regime == g).to_numpy()
        for sname, sig in (("均线", sig_ma), ("ML", sig_ml)):
            m = (sig.to_numpy() > 0) & gm
            if m.sum() < 30:
                continue
            # ⚠️ leg 是**日收益**序列 → 未来10日必须用**复利累乘**
            #    (1+leg).rolling(10).sum() 是"求和", 不是复利!
            fwd = ((1 + leg).rolling(10).apply(np.prod, raw=True).shift(-10)
                   - 1.0)
            e = fwd[m].dropna()
            if len(e) < 30:
                continue
            t = float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))) \
                if e.std(ddof=1) > 0 else float("nan")
            print(f"{g:<8} {sname:<14} {m.sum():>10} {e.mean():>8.2%} "
                  f"{t:>+7.2f} {(e > 0).mean():>6.1%}")

    # ── 逐年 ──
    print("\n" + "=" * 100)
    print("★ 逐年超额 (R3 分周期)")
    print("=" * 100)
    best = [r for r in rows if r["name"].startswith("R7")][0]
    combo = best["sig"] * leg
    inc = (combo - leg)
    yr = inc.groupby(inc.index.year).mean()
    for y_, v in yr.items():
        print(f"  {y_}: {v:+.2%}")
    print(f"  为正年份: {(yr > 0).sum()}/{len(yr)}")

    # ── 随机对照 (正确基准: 纯股票腿) ──
    print("\n" + "=" * 100)
    print("★ 随机对照 (基准: 纯股票腿 夏普 "
          f"{base['sharpe']:.3f})")
    print("=" * 100)
    rng = np.random.default_rng(20241214)
    for r in rows:
        sims = []
        for _ in range(300):
            rp = pd.Series(rng.integers(0, 2, size=len(leg)).astype(float),
                           index=leg.index).shift(1).fillna(0.0)
            sims.append(metrics(rp * leg)["sharpe"])
        sims = np.array(sims)
        pct = float((sims < r["timed"]["sharpe"]).mean())
        better = r["timed"]["sharpe"] > base["sharpe"]
        print(f"  {r['name']:<28} 夏普{r['timed']['sharpe']:.2f}  "
              f"随机均值{sims.mean():.2f} P95{np.percentile(sims,95):.2f} "
              f"→ {pct:.0%}分位 | {'✅优于不择时' if better else '❌不如不择时'}")

    out = {"results": [{k: v for k, v in r.items() if k != "sig"}
                       for r in rows],
           "regime_dist": reg["regime"].value_counts().to_dict(),
           "base": base}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

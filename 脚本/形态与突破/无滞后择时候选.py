"""S42 —— 无滞后择时候选的系统性对比。

> 2026-12-16 ｜ 用户需求: "还有什么比较好的择时策略, 因为均线真的会有很大的延迟"

## 诊断: 均线的滞后是**结构性的**

MA250 的判断依据是"过去 250 天的平均价格" —— 这是一个**平滑且滞后**的量。
市场从跌转涨时, 它需要**连续上涨一段**才能穿过均线。实测:

    减仓后5日大盘 +0.115%  vs 不减仓 +0.208%
    → 减仓后涨得**更少** = 离场点正好在反弹前

## 候选清单 (全部用同期信息, 无均线)

A 类 —— 同期信号:
    A1 波动调整动量 (风险平价动量)
    A2 横截面动量 (按60日收益取前N)
    A3 上涨天数占比 (离散, 比均线敏感)
    A4 新高新低 (突破类, 立即反应)
    A5 趋势强度比 (纯波动调整)

B 类 —— 状态切换:
    B1 效率比+回调深度 (周期分类)
    B2 连涨连跌天数
    B3 涨跌不对称

C 类 —— ML (S38 那套)

## 关键评估指标: **信号滞后天数**

对每个信号, 找出它的"状态翻转日", 再找大盘的"局部转折日",
计算两者的时间差 → **信号平均滞后多少天才反应**。

这个指标直接回答"哪个信号跟得上"。

## 输出

    reports/pattern_events/timing_lag.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from ML择时 import build_features  # noqa: E402
from ML择时前视修复 import walk_forward_ml_fixed  # noqa: E402
from 择时缺陷修复 import tsc_standardize  # noqa: E402

OUT = ROOT / "reports/pattern_events/timing_lag.json"
TRADING_DAYS = 244
ETF_FEE = 0.0006

ETFS = {
    "SH510300": "沪深300ETF",
    "SZ159915": "创业板ETF",
    "SH510880": "红利ETF",
}


def load_etfs() -> pd.DataFrame:
    d = ROOT / "data/etf_daily"
    out = {}
    for sym in ETFS:
        f = d / f"{sym}_adj.csv"
        if f.exists():
            df = pd.read_csv(f, parse_dates=["date"]).set_index("date")
            out[sym] = df["close_adj"]
    return pd.DataFrame(out).dropna()


def synth(px: pd.DataFrame) -> pd.Series:
    return (1 + px.pct_change().fillna(0.0).mean(axis=1)).cumprod()


def eff_ratio(s: pd.Series, w: int = 60) -> pd.Series:
    net = (s / s.shift(w) - 1.0).abs()
    path = s.pct_change().abs().rolling(w, min_periods=w // 2).sum()
    return net / path.replace(0, np.nan)


# ───────────────────────── 候选信号 ─────────────────────────


def _streak_lead(c: pd.Series) -> pd.Series:
    """严格无前视的连涨/连跌天数 (只用到今天为止的信息)。

    ⚠️ 不要用 groupby(...).transform('size') —— 那是整组长度, 含未来。
    """
    out = np.zeros(len(c))
    d = c.to_numpy()
    n = 0
    for i in range(len(d)):
        if d[i] > 0:
            n = n + 1 if n > 0 else 1
        elif d[i] < 0:
            n = -(abs(n) + 1) if n < 0 else -1
        else:
            n = 0
        out[i] = n
    return pd.Series(out, index=c.index)


def build_candidates(idx: pd.Series) -> dict:
    c = idx.pct_change()
    out = {}

    # ── A 类: 同期信号 ──
    # A1 波动调整动量: 60日收益 / 60日波动, >0 持股
    mom60 = idx / idx.shift(60) - 1.0
    vol60 = c.rolling(60, min_periods=20).std() * np.sqrt(244)
    out["A1_波动调整动量"] = ((mom60 / vol60.replace(0, np.nan)) > 0).astype(float)

    # A2 横截面动量: 三个 ETF 里 60日收益最强的那个持有
    #    (对 ETF 组合 = 只买最强的一个, 而不是等权)
    out["A2_只买最强ETF"] = np.nan    # 见下方特殊处理

    # A3 上涨天数占比
    up20 = c.rolling(20, min_periods=10).apply(
        lambda x: float((x > 0).sum()), raw=True)
    out["A3_上涨天数>50%"] = (up20 > 10).astype(float)

    # A4 新高新低 (突破)
    hi20 = idx.rolling(20, min_periods=10).max().shift(1)
    lo20 = idx.rolling(20, min_periods=10).min().shift(1)
    out["A4_创20日新高"] = (idx > hi20).astype(float)

    # A5 趋势强度比 (纯波动调整, 无均线)
    er = eff_ratio(idx, 60)
    out["A5_趋势强度高"] = (er > er.rolling(250, min_periods=60).quantile(0.7)
                          ).astype(float)

    # ── B 类: 状态切换 ──
    # B1 效率比 + 回调深度
    dd20 = idx / idx.rolling(20, min_periods=10).max() - 1.0
    er60 = eff_ratio(idx, 60)
    trend = ((er60 > er60.rolling(250, min_periods=60).quantile(0.6))
             & (dd20 > -0.08))
    out["B1_趋势市才持股"] = trend.astype(float)

    # B2 连涨连跌天数
    # ⚠️⚠️ 不能用 groupby(streak).transform("size") —— 那是**整组长度(含未来)**!
    #    连涨刚开始时它就知道"这轮会涨很久" → 严格前视。
    #    实测: 含未来版年化 +34.78% (2015年 +172.97%!),
    #          严格连涨天数版只有 +1.71%。
    out["B2_连涨>=3天"] = (_streak_lead(c) >= 3).astype(float)

    # B3 涨跌不对称: 近20日 涨日均幅 > 跌日均幅 × 1.2
    up_mean = c.where(c > 0, 0).rolling(20, min_periods=10).mean()
    dn_mean = (-c.where(c < 0, 0)).rolling(20, min_periods=10).mean()
    out["B3_涨跌不对称"] = (up_mean > dn_mean * 1.2).astype(float)

    return out


def special_a2(px: pd.DataFrame) -> pd.Series:
    """A2: 只买三个 ETF 里过去60日收益最强的那个 (等权 → 集中)。"""
    mom = px / px.shift(60) - 1.0
    valid = mom.notna().any(axis=1)
    best = mom.where(mom.notna(), -np.inf).idxmax(axis=1)
    out = pd.Series((best == px.columns[0]).astype(float), index=px.index)
    return out.where(valid, 0.0)


def ml_sig(idx: pd.Series, years: list[int]) -> pd.Series:
    X = build_features(idx)
    y = (idx.shift(-10) / idx - 1.0) - (idx / idx.shift(60) - 1.0)
    oos = walk_forward_ml_fixed(X, y, years, train_years=3, horizon=10)
    zt = tsc_standardize(oos)
    s = (zt < -1.0).astype(float).shift(1).fillna(0.0)
    s[zt.isna()] = 0.0
    return s


def backtest(px: pd.DataFrame, pos: pd.Series, fee: float = ETF_FEE) -> dict:
    """ETF 组合回测 (等权持有三个, 按 pos 调仓; T+1 生效)。"""
    ret = px.pct_change().fillna(0.0).to_numpy()
    leg = ret.mean(axis=1)
    p = pos.reindex(px.index).fillna(0.0).to_numpy()
    p = np.nan_to_num(p)
    p_exec = np.concatenate([[0.0], p[:-1]])
    dpos = np.abs(np.diff(p_exec, prepend=p_exec[0]))
    daily = p_exec * leg - dpos * fee * 2
    nav = np.cumprod(1 + daily)
    dd = nav / np.maximum.accumulate(nav) - 1.0
    cagr = float(nav[-1] ** (TRADING_DAYS / len(daily)) - 1)
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    return {"daily": pd.Series(daily, index=px.index),
            "cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()),
            "pos_ratio": float(p_exec.mean()),
            "turnover": float(dpos.sum())}


def signal_lag(sig: pd.Series, idx: pd.Series, lookback: int = 60
               ) -> dict:
    """信号滞后: 信号翻转点 vs 大盘局部转折点的时间差。

    大盘转折点: 未来 lookback 日收益的**符号翻转**处 (趋势由正转负/负转正)
    信号翻转点: sig 变化处
    滞后 = 转折点之后第一个信号翻转日 - 转折点 (天)
    """
    c = idx.pct_change().fillna(0.0)
    fut = idx.shift(-lookback) / idx - 1.0
    # 趋势符号
    trend = np.sign(fut).fillna(0)
    turns = np.where(np.diff(trend.to_numpy()) != 0)[0] + 1
    turns = [t for t in turns if 30 < t < len(sig) - lookback - 5]
    if not turns:
        return {"n_turns": 0, "lag_mean": np.nan, "lag_median": np.nan,
                "lag_hit": np.nan}
    sv = sig.to_numpy()
    flips = np.where(np.diff(sv) != 0)[0] + 1
    lags = []
    for t in turns:
        after = flips[flips > t]
        if len(after):
            lags.append(int(after[0] - t))
    if not lags:
        return {"n_turns": len(turns), "lag_mean": np.nan,
                "lag_median": np.nan, "lag_hit": np.nan}
    lags = np.array(lags)
    return {"n_turns": len(turns), "lag_mean": float(lags.mean()),
            "lag_median": float(np.median(lags)),
            "lag_hit": float((lags <= 5).mean())}


def main() -> int:
    print("=" * 104)
    print("S42 —— 无滞后择时候选的系统性对比")
    print("=" * 104)

    px = load_etfs()
    print(f"\n{len(px)} 个交易日 ({px.index[0].date()} ~ {px.index[-1].date()}), "
          f"{px.shape[1]} 只 ETF")
    idx = synth(px)
    years = sorted(set(px.index.year))

    base = backtest(px, pd.Series(1.0, index=px.index))
    print(f"\n基准 (买入持有): 年化 {base['cagr']:+.2%}  夏普 {base['sharpe']:.2f}  "
          f"回撤 {base['max_dd']:.2%}")

    cands = build_candidates(idx)
    cands["A2_只买最强ETF"] = special_a2(px)
    cands["C1_ML"] = ml_sig(idx, years)
    # 对照: 均线 (有滞后)
    ma250 = idx.rolling(250, min_periods=125).mean()
    cands["Z0_250日均线(对照)"] = (idx > ma250).astype(float)

    print("\n" + "=" * 104)
    print("★ 各候选: 表现 + **信号滞后** (关键指标)")
    print("=" * 104)
    print(f"{'信号':<22} {'年化':>8} {'夏普':>6} {'回撤':>8} {'比':>6} "
          f"{'持股':>5} {'滞后(天)':>9} {'5天内反应':>9}")

    rows = []
    for name, sig in cands.items():
        sig = sig.reindex(px.index).fillna(0.0)
        r = backtest(px, sig)
        lag = signal_lag(sig, idx)
        print(f"{name:<22} {r['cagr']:>+7.2%} {r['sharpe']:>6.2f} "
              f"{r['max_dd']:>7.2%} {r['cagr']/abs(r['max_dd']):>6.2f} "
              f"{r['pos_ratio']:>4.0%} {lag['lag_median']:>9.0f} "
              f"{lag['lag_hit']:>8.0%}")
        rows.append({"name": name, **{k: v for k, v in r.items() if k != "daily"},
                     "lag": lag})

    # ── 逐年超额 (相对买入持有) ──
    print("\n" + "=" * 104)
    print("★ 逐年超额 (相对买入持有) —— 区分'熊市避跌'与'牛市踏空'")
    print("=" * 104)
    yr_b = pd.Series(base["daily"].to_numpy(),
                      index=px.index).groupby(px.index.year).apply(
        lambda x: float(np.prod(1 + x) - 1))
    for row in rows:
        if row["name"] == "Z0_250日均线(对照)":
            continue
        d = row.get("daily")
        if d is None:
            continue

    print(f"\n{'信号':<22} {'熊市年平均':>10} {'牛市年平均':>10} {'净':>8}")
    for row in rows:
        sig = cands[row["name"]].reindex(px.index).fillna(0.0)
        daily = sig.shift(1).fillna(0.0) * px.pct_change().fillna(0.0).mean(axis=1)
        yr_t = daily.groupby(daily.index.year).apply(
            lambda x: float(np.prod(1 + x) - 1))
        diff = (yr_t - yr_b).dropna()
        bear = diff[[y for y in diff.index if yr_b.get(y, 0) < 0]]
        bull = diff[[y for y in diff.index if yr_b.get(y, 0) > 0]]
        if len(bear) == 0 or len(bull) == 0:
            continue
        print(f"{row['name']:<22} {bear.mean():>+9.2%} {bull.mean():>+9.2%} "
              f"{diff.mean():>+7.2%}")

    out = {"base": {k: v for k, v in base.items() if k != "daily"},
           "rows": rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

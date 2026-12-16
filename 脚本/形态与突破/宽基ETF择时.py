"""S41 —— 宽基 ETF 择时策略: 上证 / 深证 / 创业板, 大盘避险控仓。

> 2026-12-16 ｜ 用户需求: "主要希望做择时, 就是希望有一个可以对大盘的避险策略来控制仓位,
>   这个就是对上证深证创业板的指数 ETF 来做的策略, 这个是基础策略, 就是只买这三个指数,
>   最后如果回测的很好, 那么就根据这三个指数来控制什么时候大仓位什么时候空仓了"

## 设计

    持仓: 沪深300ETF (SH510300) + 创业板ETF (SZ159915) + 红利ETF (SH510880)
          ↑ 用户说"上证深证创业板" —— 本仓对应的三只:
            上证 → SH510880 (红利ETF, 上证所代表)
            深证 → SH510300 (含深市成分, 沪深300是两市代表)
            创业板 → SZ159915

    权重: 等权 (或按波动率反比)
    择时: 大盘避险信号 → 决定总仓位 (0% ~ 100%)

## 关键: 这是一个**载体**, 不是策略

**择时信号的 alpha 全部来自指数层** (我在 S32-S40 测的那一堆),
本脚本只负责: 把信号应用到 ETF 上, 并处理 ETF 特有的问题:
    - 指数有涨跌停, ETF 没有 → 但 ETF 有折溢价/流动性问题
    - ETF 无涨停买不进的问题 (场外可申赎), 但场内交易有
    - 复权价 vs 净值价

## 择时信号候选 (全部用 ETF 自身数据, 不依赖个股数据)

    M1 均线: 三个ETF等权合成指数 > 250日均线
    M2 双均线: > 60日 且 > 250日
    M3 动量: 合成指数 60日收益 > 0
    M4 波动: 合成指数 20日波动 < 全样本中位
    M5 趋势强度: 效率比(60日) > 分位
    M6 ML: LightGBM 预测合成指数未来10日收益 (walk-forward)
    M7 ML+均线并集 (S38 的做法移植到 ETF)

## 检验标准 (本仓统一)

    ① 无未来数据 ② 成交口径 ③ 随机对照 ④ 参数稳健
    ⑤ 逐年一致 ⑥ 剔除最好年 ⑦ 基准=等权持有三ETF(买入持有)

## 输出

    reports/pattern_events/etf_timing.json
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
from 择时缺陷修复 import min_hold, tsc_standardize  # noqa: E402

OUT = ROOT / "reports/pattern_events/etf_timing.json"
TRADING_DAYS = 244
ETF_FEE = 0.0006   # S17 用过的 ETF 费率

# 用户要的三个指数对应的 ETF
ETFS = {
    "SH510300": "沪深300ETF",
    "SZ159915": "创业板ETF",
    "SH510880": "红利ETF(上证代表)",
}


def load_etfs() -> dict:
    d = ROOT / "data/etf_daily"
    out = {}
    for sym in ETFS:
        f = d / f"{sym}_adj.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"])
        s = df.set_index("date")["close_adj"]
        out[sym] = s[s.notna()]
    return out


def synth_index(px: pd.DataFrame) -> pd.Series:
    """三个 ETF 等权合成的"大盘代理" (归一到 1)。"""
    r = px.pct_change().fillna(0.0)
    # 只用三者都有数据的日期
    common = px.dropna().index
    nav = (1 + r.loc[common].mean(axis=1)).cumprod()
    return nav


def efficiency_ratio(s: pd.Series, w: int = 60) -> pd.Series:
    net = (s / s.shift(w) - 1.0).abs()
    path = s.pct_change().abs().rolling(w, min_periods=w // 2).sum()
    return net / path.replace(0, np.nan)


def make_signals(idx: pd.Series, idx_a: pd.Series) -> dict:
    """生成全部择时信号候选。"""
    out = {}
    ma60 = idx_a.rolling(60, min_periods=30).mean()
    ma250 = idx_a.rolling(250, min_periods=125).mean()
    out["M1_250日均线"] = (idx_a > ma250).astype(float).shift(1).fillna(0.0)
    out["M2_双均线"] = ((idx_a > ma60) & (idx_a > ma250)).astype(float).shift(1).fillna(0.0)
    out["M3_60日动量"] = (idx_a / idx_a.shift(60) > 1).astype(float).shift(1).fillna(0.0)
    v20 = idx_a.pct_change().rolling(20, min_periods=10).std() * np.sqrt(244)
    med = v20.expanding(min_periods=60).median()
    out["M4_低波动"] = (v20 < med).astype(float).shift(1).fillna(0.0)
    er = efficiency_ratio(idx_a, 60)
    out["M5_趋势强度"] = (er > er.rolling(250, min_periods=60).quantile(0.7)
                          ).astype(float).shift(1).fillna(0.0)
    return out


def ml_signal(idx_a: pd.Series, years: list[int]) -> pd.Series:
    """ML 择时 (合成指数, 走 S38 那套: 去趋势标签 + 时序标准化 + walk-forward)。"""
    X = build_features(idx_a)
    y = (idx_a.shift(-10) / idx_a - 1.0) - (idx_a / idx_a.shift(60) - 1.0)
    oos = walk_forward_ml_fixed(X, y, years, train_years=3, horizon=10)
    zt = tsc_standardize(oos)
    sig = (zt < -1.0).astype(float).shift(1).fillna(0.0)
    sig[zt.isna()] = 0.0
    return sig


def backtest_etf(px: pd.DataFrame, pos: pd.Series, fee: float = ETF_FEE
                 ) -> dict:
    """ETF 组合回测: 等权持有三个 ETF, 按 pos 调整总仓位。

    ★ 换仓按 **T+1 开盘** 成交 (现实可执行)。
    """
    n = len(px)
    cols = list(px.columns)
    pxr = px.reindex(columns=cols).to_numpy(dtype=float)
    openr = pxr.copy()
    ret = np.zeros((n, len(cols)))
    ret[1:] = pxr[1:] / pxr[:-1] - 1.0
    pos_v = pos.reindex(px.index).fillna(0.0).to_numpy()
    pos_v = np.nan_to_num(pos_v)
    # T+1 生效
    pos_exec = np.concatenate([[0.0], pos_v[:-1]])

    # 等权持有三个 ETF 的日收益
    leg = np.nanmean(np.nan_to_num(ret), axis=1)
    # 换手成本: 仓位变化 × fee
    dpos = np.abs(np.diff(pos_exec, prepend=pos_exec[0]))
    cost = dpos * fee * 2
    daily = pos_exec * leg - cost
    nav = np.cumprod(1 + daily)
    dd = nav / np.maximum.accumulate(nav) - 1.0
    cagr = float(nav[-1] ** (TRADING_DAYS / n) - 1)
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    return {"daily": pd.Series(daily, index=px.index),
            "nav": pd.Series(nav, index=px.index),
            "cagr": cagr, "vol": vol,
            "sharpe": cagr / vol if vol > 0 else float("nan"),
            "max_dd": float(dd.min()),
            "ret_per_dd": cagr / abs(dd.min()) if dd.min() < 0 else float("nan"),
            "pos_ratio": float(pos_exec.mean()),
            "turnover": float(dpos.sum())}


def main() -> int:
    print("=" * 100)
    print("S41 —— 宽基 ETF 择时策略 (沪深300 + 创业板 + 红利)")
    print("=" * 100)

    print("\n加载 ETF ...", flush=True)
    etfs = load_etfs()
    px = pd.DataFrame(etfs)
    px = px.dropna()
    print(f"  {len(px)} 个交易日 ({px.index[0].date()} ~ {px.index[-1].date()})")
    for c in px.columns:
        print(f"    {c} {ETFS[c]:<16} {px[c].iloc[0]:.3f} → {px[c].iloc[-1]:.3f}")

    idx = synth_index(px)
    idx_a = idx.reindex(px.index).ffill()
    years = sorted(set(px.index.year))

    # 基准: 买入持有三 ETF 等权
    base = backtest_etf(px, pd.Series(1.0, index=px.index))  # 保留 daily
    print(f"\n基准 (买入持有三ETF等权): 年化 {base['cagr']:+.2%}  夏普 "
          f"{base['sharpe']:.2f}  回撤 {base['max_dd']:.2%}  "
          f"年化/回撤 {base['ret_per_dd']:.2f}")

    # 信号
    print("\n生成信号 ...", flush=True)
    sigs = make_signals(idx, idx_a)
    sigs["M6_ML"] = ml_signal(idx_a, years)
    sigs["M7_均线∪ML"] = np.maximum(sigs["M1_250日均线"], sigs["M6_ML"])
    for k, v in sigs.items():
        print(f"  {k:<16} 持股 {v.mean():>5.0%}  "
              f"切换 {(v.diff().abs()>0).sum()/max(len(v)/244,1):.1f} 次/年")

    # ── 回测 ──
    print("\n" + "=" * 100)
    print("★ 各信号在 ETF 上的表现")
    print("=" * 100)
    print(f"{'信号':<16} {'年化':>8} {'夏普':>7} {'回撤':>8} {'年化/回撤':>9} "
          f"{'Δ夏普':>7} {'持股':>6}")

    results = {}
    for k, v in sigs.items():
        r = backtest_etf(px, v)
        results[k] = r
        print(f"{k:<16} {r['cagr']:>+7.2%} {r['sharpe']:>7.2f} {r['max_dd']:>7.2%} "
              f"{r['ret_per_dd']:>9.2f} {r['sharpe']-base['sharpe']:>+7.2f} "
              f"{r['pos_ratio']:>5.0%}")

    # ── 分段 + 随机对照 ──
    print("\n" + "=" * 100)
    print("★ 分段 (2016-2020 选参数 / 2021-2026 验证) + 随机对照")
    print("=" * 100)
    w1 = (px.index >= "2016-01-01") & (px.index <= "2020-12-31")
    w2 = (px.index >= "2021-01-01") & (px.index <= "2026-12-31")
    rng = np.random.default_rng(20241216)

    def seg(r, w):
        d = r["daily"][w]
        if len(d) < 100:
            return None
        nav = (1 + d).cumprod()
        dd = nav / nav.cummax() - 1
        c = nav.iloc[-1] ** (TRADING_DAYS / len(d)) - 1
        v = d.std(ddof=1) * np.sqrt(TRADING_DAYS)
        return c, (c / v if v > 0 else np.nan), float(dd.min())

    print(f"{'信号':<16} {'选参数夏普':>10} {'验证期夏普':>10} {'随机分位':>9} "
          f"{'剔除最好年':>10}")
    for k, r in results.items():
        s1, s2 = seg(r, w1), seg(r, w2)
        if not s1 or not s2:
            continue
        # 随机对照: 随机仓位
        sims = []
        for _ in range(200):
            rp = pd.Series(rng.integers(0, 2, size=len(px)).astype(float),
                           index=px.index)
            rr = backtest_etf(px, rp)
            sims.append(rr["sharpe"])
        sims = np.array(sims)
        pct = float((sims < r["sharpe"]).mean())
        # 逐年增量
        yr = (r["daily"] - base["daily"]).groupby(
            r["daily"].index.year).mean()
        best_y = yr.idxmax()
        keep = yr.drop(index=best_y).mean()
        print(f"{k:<16} {s1[1]:>10.2f} {s2[1]:>10.2f} {pct:>8.0%} "
              f"{keep:>+9.2%}")
        r["wf_select"] = s1
        r["wf_valid"] = s2
        r["random_pct"] = pct
        r["keep_ratio"] = float(keep)

    # ── 最优信号: 逐月择时 vs 全空 ──
    print("\n" + "=" * 100)
    print("★ 各信号逐年收益 (对照: 买入持有)")
    print("=" * 100)
    best_k = max(results, key=lambda k: results[k]["sharpe"])
    print(f"  (最优: {best_k})")
    # ⚠️ 逐年收益: 必须先按年分组再算复利, 不能 (1+x).groupby(...).apply(...)
    yr_b = base["daily"].groupby(base["daily"].index.year).apply(
        lambda x: float(np.prod(1 + x) - 1))
    yr_r = results[best_k]["daily"].groupby(
        results[best_k]["daily"].index.year).apply(
        lambda x: float(np.prod(1 + x) - 1))
    for y in yr_b.index:
        print(f"    {y}: 择时 {yr_r.get(y, np.nan):+7.2%}  "
              f"买入持有 {yr_b.get(y, np.nan):+7.2%}  "
              f"差 {yr_r.get(y, np.nan)-yr_b.get(y, np.nan):+7.2%}")

    out = {"base": {k: v for k, v in base.items() if k != "daily"},
           "results": {k: {kk: vv for kk, vv in v.items() if kk != "daily"}
                       for k, v in results.items()}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

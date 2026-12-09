#!/usr/bin/env python3
"""幸存者偏差诊断: 把策略收益拆成「股票池偏差」和「真实选股 alpha」两部分.

背景:
    本项目的股票池 csi300.txt 是**当前(2026-11)成分股快照**, 300 只全部标注
    2010-01-04 ~ 2026-11-18. 用它回测 2020-2026 有两个问题:
      1. 前视偏差: 42 只成分股在 2020-01-02 时尚未上市(最晚 2025-07-16)
      2. 幸存者偏差: 2020 年真实 CSI300 里、后来被剔除或退市的公司全部缺席

做法:
    构造一个「幸存者匹配基准」= 每个交易日等权持有全部 300 只(每日再平衡),
    它和策略用**同一个(有偏的)股票池**, 因此:
        策略 - 真实沪深300  = 股票池偏差 + 选股alpha + 择时/仓位管理
        策略 - 等权300只    = 纯选股alpha + 择时/仓位管理
    第二项才是策略真正赚到的钱.

用法:
    python 脚本/工具/analyze_survivorship.py
"""

from pathlib import Path
import sys
import os

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
QLIB_DIR = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")
REPORTS = os.path.join(PROJECT, "reports")

T0 = pd.Timestamp("2020-01-02")
T1 = pd.Timestamp("2026-11-17")
TRADING_DAYS = 252


# ---------------------------------------------------------------- 数据读取


def load_calendar() -> pd.DatetimeIndex:
    p = os.path.join(QLIB_DIR, "calendars", "day.txt")
    return pd.to_datetime(pd.read_csv(p, sep="\t", header=None)[0])


def load_close(sym: str, cal: pd.DatetimeIndex) -> pd.Series:
    """读 qlib bin. 首个 float32 是 start_index, 不是数据."""
    p = os.path.join(QLIB_DIR, "features", sym, "close.day.bin")
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    raw = np.fromfile(p, dtype="<f4")
    si = int(raw[0])
    data = raw[1:]
    return pd.Series(data, index=cal[si : si + len(data)])


def load_pool() -> pd.DataFrame:
    p = os.path.join(QLIB_DIR, "instruments", "csi300.txt")
    pool = pd.read_csv(
        p, sep="\t", header=None, names=["sym", "start", "end"], parse_dates=["start", "end"]
    )
    p2 = os.path.join(QLIB_DIR, "instruments", "all.txt")
    allinst = pd.read_csv(
        p2, sep="\t", header=None, names=["sym", "start", "end"], parse_dates=["start", "end"]
    )
    return pool.merge(allinst, on="sym", suffixes=("_pool", "_data"))


# ---------------------------------------------------------------- 指标


def nw_t(x: np.ndarray, lag: int = 5) -> float:
    """Newey-West 修正 t 值. 必须用 numpy 做位置切片配对."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < lag + 5:
        return float("nan")
    mu = x.mean()
    lrv = float(((x - mu) ** 2).mean())
    for l in range(1, lag + 1):
        lrv += 2.0 * (1.0 - l / (lag + 1.0)) * float(((x[l:] - mu) * (x[:-l] - mu)).mean())
    if lrv <= 0:
        return float("nan")
    return float(mu / np.sqrt(lrv / n))


def plain_t(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / np.sqrt(n))) if sd > 0 else float("nan")


def stats(r: pd.Series, bench: pd.Series | None = None) -> dict:
    r = r.dropna()
    n = len(r)
    cum = (1.0 + r).cumprod()
    total = cum.iloc[-1] - 1.0
    years = n / TRADING_DAYS
    ann = (1.0 + total) ** (1.0 / years) - 1.0
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    dd = cum / cum.cummax() - 1.0
    out = {
        "交易日": n,
        "累计收益": total,
        "年化收益": ann,
        "年化波动": vol,
        "夏普": (r.mean() * TRADING_DAYS) / vol if vol > 0 else np.nan,
        "最大回撤": dd.min(),
    }
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        ex = (r.reindex(b.index) - b).dropna()
        te = ex.std(ddof=1) * np.sqrt(TRADING_DAYS)
        out["跟踪误差"] = te
        out["信息比率"] = (ex.mean() * TRADING_DAYS) / te if te > 0 else np.nan
        out["超额累计"] = (1.0 + ex).cumprod().iloc[-1] - 1.0
        out["超额t值"] = plain_t(ex.to_numpy())
        out["超额NW-t"] = nw_t(ex.to_numpy())
    return out


# ---------------------------------------------------------------- 主流程


def main() -> int:
    os.makedirs(REPORTS, exist_ok=True)
    cal = load_calendar()
    pool = load_pool()
    print(f"股票池 csi300: {len(pool)} 只 (当前成分股快照)\n")

    # ---- 1. 未来股票检验 ----
    fut = pool[pool["start_data"] > T0]
    print("=" * 76)
    print(" 检验 1: 股票池里有多少是「回测开始后才上市」的股票")
    print("=" * 76)
    print(f"  2020-01-02 已上市: {len(pool) - len(fut)} 只")
    print(f"  2020-01-02 未上市: {len(fut)} 只  ({len(fut)/len(pool):.1%})")
    if len(fut):
        print(f"  上市时间范围: {fut['start_data'].min().date()} ~ {fut['start_data'].max().date()}")
        print("  -> 这是前视偏差的直接证据: 用「未来会进入 CSI300」的公司回测历史")
        print("     典型样本(最晚上市的 8 只):")
        for _, r in fut.nlargest(8, "start_data")[
            ["sym", "start_data", "end_data"]
        ].iterrows():
            print(f"       {r['sym']}  上市 {r['start_data'].date()}")

    # ---- 2. 等权持有全部 300 只 (幸存者匹配基准) ----
    print("\n" + "=" * 76)
    print(" 检验 2: 完全不选股, 等权持有这 300 只, 收益是多少")
    print("=" * 76)
    closes = {}
    for sym in pool["sym"]:
        s = load_close(sym, cal).dropna()
        s = s[(s.index >= T0) & (s.index <= T1)]
        if len(s) > 200:
            closes[sym] = s
    px = pd.DataFrame(closes)
    eq_ret = px.pct_change().mean(axis=1).fillna(0.0)  # 每日再平衡等权
    eq_ret = eq_ret[eq_ret.index >= T0]
    print(f"  样本 {px.shape[1]} 只, {len(eq_ret)} 个交易日")
    eq_cum = (1 + eq_ret).cumprod()
    print(f"  等权 300 只 累计收益: {eq_cum.iloc[-1]-1:.2%}")
    print("  分年度:")
    for y, g in eq_ret.groupby(eq_ret.index.year):
        print(f"    {y}: {(1+g).prod()-1:>8.2%}")

    # ---- 3. 与真实基准对比 ----
    print("\n" + "=" * 76)
    print(" 检验 3: 幸存者偏差到底贡献了多少")
    print("=" * 76)
    bench_pkl = os.path.join(
        PROJECT, "mlruns", "326672782238637665",
        "ff578e8885824ca59c3737c97c60f498", "artifacts", "portfolio_analysis",
        "report_normal_1day.pkl",
    )
    rep = pd.read_pickle(bench_pkl)
    rep.index = pd.to_datetime(rep.index)
    strat = rep["return"].astype(float)
    real_bench = rep["bench"].astype(float)

    rows = []
    for name, r, b in [
        ("策略(LightGBM+Alpha158)", strat, real_bench),
        ("等权持有300只(幸存者匹配基准)", eq_ret, real_bench),
        ("真实沪深300", real_bench, None),
    ]:
        s = stats(r, b)
        s["序列"] = name
        rows.append(s)
    df = pd.DataFrame(rows).set_index("序列")
    print(df.to_string(float_format=lambda x: f"{x:>10.4f}"))

    # ---- 4. 策略相对幸存者匹配基准 ----
    print("\n" + "=" * 76)
    print(" 检验 4: 策略相对「同一个有偏股票池的等权组合」还剩多少 alpha")
    print("=" * 76)
    eqb = eq_ret.reindex(strat.index).ffill().fillna(0.0)
    s = stats(strat, eqb)
    for k, v in s.items():
        print(f"  {k:<12}: {v if isinstance(v, str) else round(v, 4)}")

    # ---- 5. 收益集中度 ----
    print("\n" + "=" * 76)
    print(" 检验 5: 收益是否集中在少数几天")
    print("=" * 76)
    sr = strat.dropna()
    order = sr.sort_values(ascending=False)
    tot = sr.sum()
    for k in (1, 5, 10, 20, 60):
        print(f"  最好的 {k:>3} 天贡献了总日收益的 {order.iloc[:k].sum()/tot:>6.1%}")
    print(f"  日收益 > 5% 的天数: {(sr>0.05).sum()} 天;  < -5% 的天数: {(sr<-0.05).sum()} 天")
    print(f"  单日最大涨幅: {sr.max():.2%}   最大跌幅: {sr.min():.2%}")

    # ---- 6. beta 分解 ----
    print("\n" + "=" * 76)
    print(" 检验 6: 策略收益里有多少来自 beta")
    print("=" * 76)
    for bname, bser in [("真实沪深300", real_bench), ("等权300只", eqb)]:
        b = bser.reindex(strat.index)
        d = pd.concat([strat, b], axis=1).dropna()
        y, x = d.iloc[:, 0].values, d.iloc[:, 1].values
        beta = np.polyfit(x, y, 1)[0]
        alpha_d = y - beta * x
        print(f"  对 {bname:<12}: beta = {beta:>6.3f}   日alpha = {alpha_d.mean()*TRADING_DAYS:>7.2%}  "
              f"alpha的NW-t = {nw_t(alpha_d):>6.2f}")

    # ---- 保存 ----
    out = {
        "未来股票数": int(len(fut)),
        "股票池总数": int(len(pool)),
        "等权300只累计": float(eq_cum.iloc[-1] - 1),
        "等权300只分年度": {
            str(y): float((1 + g).prod() - 1) for y, g in eq_ret.groupby(eq_ret.index.year)
        },
    }
    df.to_csv(os.path.join(REPORTS, "survivorship.csv"))
    pd.Series(out).to_json(os.path.join(REPORTS, "survivorship.json"), force_ascii=False, indent=2)
    print(f"\n结果已写入 {REPORTS}/survivorship.csv 与 survivorship.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

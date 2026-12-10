#!/usr/bin/env python3
"""检查 qlib 面板的价格数据是否有异常 (S19 随机对照的疑点)。

## 为什么要查

S19 的随机对照 (把 Alpha158 打分换成随机数) 跑出了 **年化 +32.40%, IR 3.80**,
比真实模型 (IR 3.78) 还高。这不可能是"选股能力"。

而且随机组合的平均持仓市值占比只有 **0.67%** (几乎全是现金) ——
一个几乎空仓的组合不可能有 21% 的年化波动和 +32% 的收益。
**说明 qlib 的回测/数据层有问题**, 而不是策略有问题。

本脚本直接查 qlib 面板:
    1. 单日涨跌幅异常的次数 (超过板块制度上限)
    2. 复权因子 ($factor) 的跳变
    3. 与本仓的 TSP 面板 (data/akshare_cn_1d) 对同一只股票的价格对比
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    import qlib
    from qlib.data import D
    qlib.init(provider_uri="~/.qlib/qlib_data/cn_data_akshare", region="cn")

    insts = D.instruments(market="csi300")
    df = D.features(insts, ["$close", "$factor", "$volume"],
                    start_time="2020-01-02", end_time="2026-11-17",
                    freq="day").reset_index()
    df = df.rename(columns={"instrument": "instrument", "datetime": "date",
                            "$close": "close", "$factor": "factor",
                            "$volume": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    print(f"qlib 面板: {len(df)} 行, {df['instrument'].nunique()} 只, "
          f"{df['date'].nunique()} 个交易日")

    # ── 1. 单日涨跌幅异常 ──
    px = df.pivot_table(index="date", columns="instrument", values="close")
    r = px.pct_change()
    # 板块制度上限: 主板 ±10%, 双创 ±20% (含容差)
    codes = pd.Series(px.columns).str.slice(0, 3)
    lim = np.where(codes.isin(["300", "301", "688", "689"]).to_numpy(),
                   0.20, 0.10)
    over = {}
    for c in px.columns:
        s = r[c].dropna()
        thr = lim[list(px.columns).index(c)] + 0.005
        bad = s[s.abs() > thr]
        if len(bad):
            over[c] = (len(bad), float(bad.abs().max()),
                       str(bad.index[0].date()))
    print(f"\n=== 单日涨跌超制度上限的股票: {len(over)} / {px.shape[1]} ===")
    tot = sum(v[0] for v in over.values())
    print(f"  异常总次数 {tot}")
    for c, (n, mx, d0) in list(over.items())[:8]:
        print(f"    {c:<10} {n:>4} 次  最大 {mx:+.1%}  首现 {d0}")

    # ── 2. 复权因子跳变 ──
    fac = df.pivot_table(index="date", columns="instrument", values="factor")
    fr = fac.pct_change()
    fbad = fr[(fr.abs() > 0.01)]
    print(f"\n=== 复权因子日变动 >1% 的次数: {int(fbad.shape[0] * fbad.shape[1] if fbad.size else 0)} ===")

    # ── 3. 与本仓 TSP 面板对比 ──
    print("\n=== 与本仓 TSP 面板对比 (同一只股票) ===")
    import glob
    files = sorted(glob.glob(str(ROOT / "external/tick-stock-panel/data/"
                                    "kline_daily_enriched/date=*/part.parquet")))
    sample = [f for f in files if "2023-06" in f or "2024-03" in f]
    if sample:
        import polars as pl
        parts = [pl.read_parquet(f, columns=["symbol", "date", "close", "raw_close"])
                 for f in sample[:20]]
        tsp = pl.concat(parts, how="diagonal_relaxed")
        tsp = tsp.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
        # qlib 的 SH600000 → TSP 的 600000.SH
        tsp = tsp.with_columns(
            ("SH" + tsp["symbol"].str.slice(0, 6)).alias("qlib_code"))
        right = df[["date", "instrument", "close"]].rename(
            columns={"instrument": "qlib_code", "close": "qlib_close"})
        right["date"] = right["date"].dt.date
        m = tsp.join(pl.from_pandas(right),
                     on=["qlib_code", "date"], how="inner")
        if len(m):
            ratio = (m["qlib_close"].to_numpy() /
                     m["close"].to_numpy())
            print(f"  比对 {m.height} 行, 价格比值: "
                  f"中位 {np.median(ratio):.4f}  最小 {ratio.min():.4f}  "
                  f"最大 {ratio.max():.4f}")
            # 比值本身跳变 = 复权因子不一致
            rr = pd.Series(ratio).pct_change().abs()
            print(f"  比值的日变动 >1%: {int((rr > 0.01).sum())} 次")
            if (rr > 0.01).sum():
                i = rr[rr > 0.01].index[0]
                j = max(i - 1, 0)
                print(f"    例: 第 {j}→{i} 行, 比值 {ratio[j]:.4f} → {ratio[i]:.4f}")
        else:
            print("  没有可比对的行 (代码格式或日期不匹配)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

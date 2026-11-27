#!/usr/bin/env python3
"""数据体检: 验证收益数字是不是数据本身造出来的.

排查四个方向:
    1. 复权断裂 —— 前复权因子处理错误会制造价格跳空, 直接伪造收益
    2. 收益异常值 —— 单只股票涨幅离谱(比如 100 倍)往往不是 alpha 而是数据 bug
    3. 流动性/停牌 —— 长期停牌股的收益会被错误外推
    4. 涨跌停 —— 极端日收益说明价格序列有错

同时输出等权持有 csi300 的逐月净值, 用于和真实沪深300 对比.

用法:
    python scripts/check_data_integrity.py
"""

import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")
T0 = pd.Timestamp("2020-01-02")
T1 = pd.Timestamp("2026-11-17")

cal = pd.to_datetime(
    pd.read_csv(f"{BASE}/calendars/day.txt", sep="\t", header=None)[0]
)


def read_field(sym: str, field: str) -> pd.Series:
    """读 bin 文件. qlib bin 布局: [start_index(float32), data...]."""
    p = f"{BASE}/features/{sym}/{field}.day.bin"
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    raw = np.fromfile(p, dtype="<f4")
    si = int(raw[0])
    data = raw[1:]
    return pd.Series(data, index=cal[si : si + len(data)])


def main() -> int:
    csi = pd.read_csv(
        f"{BASE}/instruments/csi300.txt",
        sep="\t",
        header=None,
        names=["sym", "start", "end"],
    )
    syms = csi["sym"].tolist()

    print("=" * 100)
    print("  数据体检")
    print("=" * 100)

    rows = []
    for sym in syms:
        close = read_field(sym, "close")
        open_ = read_field(sym, "open")
        volume = read_field(sym, "volume")
        if close.empty:
            continue
        w = close[(close.index >= T0) & (close.index <= T1)].dropna()
        if len(w) < 100:
            continue
        # 日收益
        r = w.pct_change().dropna()
        # 首个有效日期
        first_valid = w.index[0]
        total = w.iloc[-1] / w.iloc[0] - 1
        # 最大单日涨幅/跌幅(识别价格跳空)
        rows.append(
            {
                "sym": sym,
                "首个有效日": first_valid.date(),
                "天数": len(w),
                "累计收益": total,
                "最大单日涨": r.max(),
                "最大单日跌": r.min(),
                "日收益标准差": r.std(),
                "停牌比例": 1 - len(w) / len(cal[(cal >= T0) & (cal <= T1)]),
                "成交量均值": volume.reindex(w.index).mean(),
            }
        )

    df = pd.DataFrame(rows).set_index("sym")

    print(f"\n[1] 有效样本: {len(df)} / {len(syms)} 只")
    print(f"    首个有效日晚于 2020-01-02 的: {(df['首个有效日'] > T0.date()).sum()} 只")
    late = df[df["首个有效日"] > T0.date()].sort_values("首个有效日")
    if len(late):
        print("    上市/数据起点最晚的 5 只:")
        for s, r in late.tail(5).iterrows():
            print(f"      {s}  {r['首个有效日']}")

    print(f"\n[2] 7 年累计收益分布 (2020-01-02 ~ 2026-11-17):")
    q = df["累计收益"].quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    for k, v in q.items():
        print(f"      {int(k*100):>3}% 分位: {v:+10.2%}")
    print(f"      均值: {df['累计收益'].mean():+.2%}    "
          f"中位数: {df['累计收益'].median():+.2%}")
    print(f"      负收益只数: {(df['累计收益'] < 0).sum()}")

    print(f"\n[3] 极端值检查 (复权断裂/价格跳空的信号):")
    susp = df[df["停牌比例"] > 0.3].sort_values("停牌比例", ascending=False)
    print(f"    停牌/缺失比例 > 30% 的: {len(susp)} 只")
    for s, r in susp.head(8).iterrows():
        print(f"      {s}  缺失 {r['停牌比例']:.0%}  累计 {r['累计收益']:+.1%}")
    print(f"    最大单日涨幅 Top5:")
    for s, r in df.nlargest(5, "最大单日涨").iterrows():
        print(f"      {s}  {r['最大单日涨']:+.1%}  (累计 {r['累计收益']:+.1%})")
    print(f"    最大单日跌幅 Top5:")
    for s, r in df.nsmallest(5, "最大单日跌").iterrows():
        print(f"      {s}  {r['最大单日跌']:+.1%}  (累计 {r['累计收益']:+.1%})")

    # ---- 等权组合逐月净值 ----
    print(f"\n[4] 等权持有全部有效成分股 (每日再平衡) 的表现:")
    mat = {}
    for sym in df.index:
        w = read_field(sym, "close")
        w = w[(w.index >= T0) & (w.index <= T1)]
        if len(w) > 100:
            mat[sym] = w.reindex(cal[(cal >= T0) & (cal <= T1)])
    px = pd.DataFrame(mat)
    r = px.pct_change()
    # 停牌日不能从均值里"消失": skipna 会缩小分母, 放大其余股票的权重.
    # 正确做法是停牌股当日收益记 0(持仓不变、贡献 0 收益), 分母仍是全样本数.
    ew = r.fillna(0.0).mean(axis=1)
    nav = (1 + ew).cumprod()
    years = len(ew) / 252
    ann = nav.iloc[-1] ** (1 / years) - 1
    vol = ew.std(ddof=1) * np.sqrt(252)
    print(f"    样本: {len(px.columns)} 只, {len(ew)} 个交易日")
    print(f"    累计收益: {nav.iloc[-1]-1:+.2%}    年化: {ann:+.2%}    年化波动: {vol:.2%}")
    print(f"    最大回撤: {(nav/nav.cummax()-1).min():.2%}")
    print(f"    收益前 10 大贡献股票占比的粗估: (不计算, 见下)")

    # 去掉涨幅最高的几只后还剩多少 -> 判断是否靠少数妖股撑起来
    tot = {}
    for sym in px.columns:
        s = px[sym].dropna()
        if len(s) > 100:
            tot[sym] = s.iloc[-1] / s.iloc[0] - 1
    tot = pd.Series(tot).sort_values(ascending=False)
    print(f"\n[5] 涨幅 Top10 股票: {tot.head(10).tolist()}")
    print(f"    其余 {len(tot)-10} 只的平均累计收益: {tot.iloc[10:].mean():+.2%}")
    print(f"    其余 {len(tot)-10} 只的中位数累计收益: {tot.iloc[10:].median():+.2%}")
    print(f"    Top10 贡献(等权各 1/{len(tot)}): "
          f"{tot.head(10).sum()/len(tot):+.2%} 占总涨幅 "
          f"{(nav.iloc[-1]-1):+.2%} 的 "
          f"{tot.head(10).sum()/len(tot)/max(nav.iloc[-1]-1,1e-9):.0%}")

    nav.to_csv("reports/ew_portfolio_nav.csv", encoding="utf-8-sig")
    df.to_csv("reports/data_integrity.csv", encoding="utf-8-sig")
    print("\n已写出 reports/ew_portfolio_nav.csv, reports/data_integrity.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

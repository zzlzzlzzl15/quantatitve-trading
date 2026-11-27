#!/usr/bin/env python3
"""收益归因: 把"策略超额"拆成 选股alpha / 股票池幸存者偏差 / 风格暴露 三块.

四条基准线:
    A. 真实沪深300 (SH000300)          —— 市场基准
    B. 等权持有全市场 A 股              —— 2020-01-02 时已上市的全部股票
                                          (代表"小盘股 beta", 不含成分股选择)
    C. 等权持有当前 csi300 快照 300 只   —— 相对 B 的差额 = 成分股幸存者偏差
    D. 策略 (LightGBM+Alpha158, 净收益)  —— 相对 C 的差额 = 纯选股 alpha

拆解关系:
    D - A = (D - C) + (C - B) + (B - A)
          = 选股alpha + 幸存者偏差 + 小盘股暴露

退市处理:
    股票退市后数据结束. 等权组合里它在退市日应被清算, 否则会"凭空冻结"在
    最后价格上, 严重高估. 这里在最后有效日的次日按 -100% 计入收益.

用法:
    python scripts/attribution.py
"""

import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")
# 起点用 2019-12-31: qlib 的 bench 列第一个值是 2019-12-31 -> 2020-01-02 的收益,
# 所以四条基准线必须从 2019-12-31 收盘起算, 否则基准累计会是 -4.23% 而非 qlib 的 -2.93%.
T0, T1 = pd.Timestamp("2019-12-31"), pd.Timestamp("2026-11-17")
TR = 252

cal = pd.DatetimeIndex(
    pd.to_datetime(pd.read_csv(f"{BASE}/calendars/day.txt", sep="\t", header=None)[0])
)
full_idx = cal[(cal >= T0) & (cal <= T1)]


def read_close(sym: str) -> pd.Series:
    p = f"{BASE}/features/{sym}/close.day.bin"
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    raw = np.fromfile(p, dtype="<f4")
    si = int(raw[0])
    d = raw[1:]
    return pd.Series(d, index=cal[si : si + len(d)])


def nw_t(x: np.ndarray, lag: int = 5) -> float:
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


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    nav = (1 + r).cumprod()
    yrs = len(r) / TR
    return {
        "累计收益": nav.iloc[-1] - 1,
        "年化收益": nav.iloc[-1] ** (1 / yrs) - 1,
        "年化波动": r.std(ddof=1) * np.sqrt(TR),
        "最大回撤": (nav / nav.cummax() - 1).min(),
    }


def equal_weight(syms: list[str], label: str, with_delisting: bool = True) -> pd.Series:
    """等权持有给定股票列表(每日再平衡), 返回日收益序列."""
    frames = {}
    for sym in syms:
        c = read_close(sym)
        if c.empty:
            continue
        w = c[(c.index >= T0) & (c.index <= T1)]
        if len(w) < 30:
            continue
        frames[sym] = w.reindex(full_idx)
    mat = pd.DataFrame(frames)
    mat = mat.loc[:, ~mat.columns.duplicated()]
    r = mat.pct_change()
    # 停牌日: 用 NaN 标记, 之后统一填 0(权重不变, 贡献 0 收益)
    r = r.where(mat.notna() & mat.shift(1).notna())
    if with_delisting:
        # 退市清算: 数据在区间内结束的股票, 在其最后一个有效日的次日按 -100% 计入
        arr_all = mat.to_numpy()
        for ci, sym in enumerate(mat.columns):
            arr = arr_all[:, ci]
            valid = np.flatnonzero(~np.isnan(arr))
            if len(valid) == 0:
                continue
            last_i = int(valid[-1])
            if last_i + 1 < len(full_idx):
                r.loc[full_idx[last_i + 1], sym] = -1.0
    r = r.fillna(0.0)
    ew = r.mean(axis=1)
    print(f"  [{label}] 样本 {len(mat.columns)} 只, {len(ew)} 个交易日")
    return ew


def main() -> int:
    allinst = pd.read_csv(
        f"{BASE}/instruments/all.txt",
        sep="\t",
        header=None,
        names=["sym", "start", "end"],
        parse_dates=["start", "end"],
    )
    csi = pd.read_csv(
        f"{BASE}/instruments/csi300.txt", sep="\t", header=None, names=["sym", "s", "e"]
    )

    # 2020-01-02 时已上市的全部股票
    alive = allinst[allinst["start"] <= T0]
    print("=" * 100)
    print("  收益归因分解")
    print("=" * 100)
    print(f"\n  all.txt 总股票数: {len(allinst)}")
    print(f"  {T0.date()} 时已上市: {len(alive)}")
    print(f"  csi300 快照: {len(csi)} (其中 {len(set(csi['sym']) & set(alive['sym']))} 只在回测起始日已上市)")

    # A. 沪深300 —— 直接用 qlib report 里的 bench 列(已验证与本地 SH000300 日收益完全一致,
    #    corr=1.00000000, 最大日差 0), 避免自建指数导致口径漂移
    strat_path = "reports/random_baseline_真实信号(LightGBM).csv"
    sdf = pd.read_csv(strat_path, index_col=0, parse_dates=True)
    r_strat = sdf["account"].astype(float).pct_change().fillna(0.0)
    r_idx = sdf["bench"].astype(float)

    # B. 全市场等权
    r_mkt = equal_weight(alive["sym"].tolist(), "等权全市场(2019年末已上市)")

    # C. csi300 快照等权
    r_csi = equal_weight(csi["sym"].tolist(), "等权当前csi300快照")

    series = {
        "A 沪深300指数": r_idx,
        "B 等权全市场": r_mkt,
        "C 等权csi300快照": r_csi,
        "D 策略(LightGBM)": r_strat,
    }
    j = pd.DataFrame(series).dropna()
    print("\n" + "-" * 100)
    print(f"{'基准线':<22}{'累计收益':>12}{'年化收益':>11}{'年化波动':>11}{'最大回撤':>11}")
    print("-" * 100)
    for k, v in j.items():
        s = stats(v)
        print(
            f"{k:<22}{s['累计收益']:>11.2%}{s['年化收益']:>10.2%}"
            f"{s['年化波动']:>11.2%}{s['最大回撤']:>11.2%}"
        )

    print("\n" + "=" * 100)
    print("  归因拆解 (年化收益口径)")
    print("=" * 100)
    ann = {k: stats(v)["年化收益"] for k, v in j.items()}
    parts = [
        ("策略 - 沪深300            = 总超额", ann["D 策略(LightGBM)"] - ann["A 沪深300指数"]),
        ("  其中: 策略 - 等权csi300 = 纯选股alpha", ann["D 策略(LightGBM)"] - ann["C 等权csi300快照"]),
        ("  其中: 等权csi300 - 等权全市场 = 成分股幸存者偏差", ann["C 等权csi300快照"] - ann["B 等权全市场"]),
        ("  其中: 等权全市场 - 沪深300   = 小盘股/等权风格暴露", ann["B 等权全市场"] - ann["A 沪深300指数"]),
    ]
    for name, v in parts:
        print(f"  {name:<50}{v:>+9.2%}")

    print("\n  超额收益的统计显著性 (Newey-West 修正 t 值)")
    print("-" * 100)
    for name, ex in [
        ("策略 - 沪深300", j["D 策略(LightGBM)"] - j["A 沪深300指数"]),
        ("策略 - 等权csi300", j["D 策略(LightGBM)"] - j["C 等权csi300快照"]),
        ("等权csi300 - 沪深300", j["C 等权csi300快照"] - j["A 沪深300指数"]),
        ("等权全市场 - 沪深300", j["B 等权全市场"] - j["A 沪深300指数"]),
    ]:
        t = nw_t(ex.to_numpy())
        tag = "显著" if abs(t) >= 2 else "不显著"
        print(f"  {name:<26} 年化超额 {ex.mean()*TR:>+7.2%}   NW-t {t:>6.2f}  ({tag})")

    out = pd.DataFrame({k: v for k, v in j.items()})
    out.to_csv("reports/attribution.csv", encoding="utf-8-sig")
    print("\n已写出 reports/attribution.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

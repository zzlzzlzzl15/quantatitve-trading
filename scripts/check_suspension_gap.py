#!/usr/bin/env python3
"""停牌复牌跳空专项: 量化"复权缺失"造成的虚假收益.

场景:
    A 股换股吸收合并 / 重大资产重组后复牌, 股份数变化但复权因子表未记录,
    本地数据集里表现为: 停牌若干天后复牌, close 单日跳涨 100%+ .
    真实前复权序列应该连续, 所以这种跳空是数据缺陷.

影响:
    - 等权/市值加权组合: 净值凭空跳涨
    - qlib 策略: 持仓期间遇到复牌, 账户净值会同步跳涨

注意 pandas 2.x 的 pct_change 不再自动填充 NaN, 必须先 dropna 再算收益,
否则复牌日的收益会算成 NaN. 同时停牌日不应从等权均值里"消失"(skipna 会
放大停牌股权重), 应按 0 收益计入全样本均值.

用法:
    python scripts/check_suspension_gap.py
"""

import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")
T0, T1 = pd.Timestamp("2020-01-02"), pd.Timestamp("2026-11-17")

cal = pd.DatetimeIndex(
    pd.to_datetime(pd.read_csv(f"{BASE}/calendars/day.txt", sep="\t", header=None)[0])
)


def read_field(sym: str, field: str) -> pd.Series:
    p = f"{BASE}/features/{sym}/{field}.day.bin"
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    raw = np.fromfile(p, dtype="<f4")
    si = int(raw[0])
    d = raw[1:]
    return pd.Series(d, index=cal[si : si + len(d)])


def main() -> int:
    csi = pd.read_csv(
        f"{BASE}/instruments/csi300.txt", sep="\t", header=None, names=["sym", "s", "e"]
    )
    syms = csi["sym"].tolist()

    print("=" * 104)
    print("  停牌复牌跳空专项体检")
    print("=" * 104)

    px = {}
    events = []
    for sym in syms:
        c = read_field(sym, "close")
        if c.empty:
            continue
        w = c[(c.index >= T0) & (c.index <= T1)].dropna()
        if len(w) < 100:
            continue
        px[sym] = w
        # 相邻两个有效交易日的日历间隔 >= 4 天(周末是 3 天, 需排除)
        gap = (w.index[1:] - w.index[:-1]).days
        ret = w.pct_change().to_numpy()
        for i in range(1, len(w)):
            if gap[i - 1] >= 4:
                events.append(
                    {
                        "sym": sym,
                        "停牌起": w.index[i - 1].date(),
                        "复牌日": w.index[i].date(),
                        "停牌日历天": int(gap[i - 1]),
                        "单日涨幅": ret[i],
                        "复牌前价": w.iloc[i - 1],
                        "复牌价": w.iloc[i],
                    }
                )

    ev = pd.DataFrame(events)
    print(f"\n[1] 扫描 {len(px)} 只股票, 回测区间内停牌(>=4 自然日)后复牌事件: {len(ev)} 次")
    if len(ev) == 0:
        print("    无事件")
        return 0

    susp = ev[ev["单日涨幅"].abs() > 0.30].sort_values("单日涨幅", ascending=False)
    print(f"[2] 其中单日涨跌幅 > 30% 的疑似复权缺失事件: {len(susp)} 次")
    if len(susp):
        print(susp.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    # ---- 等权组合: 停牌日按 0 收益计入全样本均值(不 skipna) ----
    print("\n[3] 等权组合: 原始 vs 停牌复牌收益按天数摊回(模拟正确复权)")
    full_idx = cal[(cal >= T0) & (cal <= T1)]
    mat = pd.DataFrame({s: v.reindex(full_idx) for s, v in px.items()})
    r_raw = mat.pct_change().fillna(0.0)  # 停牌日 -> 0
    ew_raw = r_raw.mean(axis=1)

    r_fix = r_raw.copy()
    for _, e in susp.iterrows():
        sym = e["sym"]
        if sym not in r_fix.columns:
            continue
        d0 = pd.Timestamp(e["复牌日"])
        nd = int(e["停牌日历天"])
        mask = (r_fix.index > d0 - pd.Timedelta(days=nd)) & (r_fix.index <= d0)
        seg = r_fix.loc[mask, sym]
        n_valid = int((seg != 0).sum()) or len(seg)
        daily = (1 + e["单日涨幅"]) ** (1 / max(n_valid, 1)) - 1
        r_fix.loc[mask, sym] = daily

    ew_fix = r_fix.mean(axis=1)
    for tag, x in [("原始", ew_raw), ("复权修正后", ew_fix)]:
        nav = (1 + x).cumprod()
        yrs = len(x) / 252
        print(
            f"    {tag:<12} 累计 {nav.iloc[-1]-1:>+8.2%}   年化 {nav.iloc[-1]**(1/yrs)-1:>+7.2%}   "
            f"最大回撤 {(nav/nav.cummax()-1).min():>7.2%}"
        )
    d_ann = (1 + ew_raw).prod() ** (252 / len(ew_raw)) - 1
    f_ann = (1 + ew_fix).prod() ** (252 / len(ew_fix)) - 1
    print(f"    => 复权缺失使等权组合年化虚增约 {d_ann - f_ann:+.2%}")

    # ---- 策略持仓是否踩到这些事件 ----
    print("\n[4] 策略(LightGBM) 持仓是否踩到复牌跳空")
    pos_path = (
        "mlruns/326672782238637665/ff578e8885824ca59c3737c97c60f498"
        "/artifacts/portfolio_analysis/positions_normal_1day.pkl"
    )
    if os.path.exists(pos_path) and len(susp):
        pos = pd.read_pickle(pos_path)
        held = set()
        for d in pos.index:
            row = pos.loc[d]
            if isinstance(row, (pd.DataFrame, pd.Series)):
                held.update(row.index.tolist())
        bad = set(susp["sym"]) & held
        print(f"    策略曾持有股票 {len(held)} 只, 其中涉及复牌跳空 {len(bad)} 只")
        for _, e in susp[susp["sym"].isin(bad)].iterrows():
            print(
                f"      {e['sym']}  {e['停牌起']} -> {e['复牌日']} "
                f"({e['停牌日历天']}天)  涨幅 {e['单日涨幅']:+.1%}"
            )
        print(f"    -> 若策略在复牌日仍持有, 净值会凭空跳增")
    else:
        print("    (positions 文件缺失, 跳过)")

    susp.to_csv("reports/suspension_gap_events.csv", index=False, encoding="utf-8-sig")
    print("\n已写出 reports/suspension_gap_events.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

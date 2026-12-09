#!/usr/bin/env python3
"""信号诊断: 用截面 IC 检验每个信号的方向与有效性, 并核对面板本身是否合理.

为什么必须先做这一步:
  组合回测给出负收益时, 有两种可能: (a) 信号无效; (b) 信号符号写反.
  二者只能靠"信号 vs 次日收益"的截面相关系数(IC)区分. 若某个族的 IC 显著
  反号, 就是符号问题而不是策略无效.

同时校验:
  - 面板各品种的年化收益与波动是否在合理区间(复权错误会表现为收益爆炸)
  - 等权买入持有的整体表现(作为 beta 基准)
  - 换月日收益是否已回到正常区间

用法:
    python 脚本/工具/diagnose_signals.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantlab.futures.futures_signals import SignalEngine  # noqa: E402

TRADING_DAYS = 252


def log(msg: str) -> None:
    print(msg, flush=True)


def cross_section_ic(signal: pd.DataFrame, ret: pd.DataFrame,
                     min_n: int = 8) -> pd.Series:
    """每日信号与次日收益的截面相关系数."""
    fwd = ret.shift(-1)
    ics = {}
    for d in signal.index:
        s = signal.loc[d]
        r = fwd.loc[d] if d in fwd.index else None
        if r is None:
            continue
        ok = s.notna() & r.notna()
        if ok.sum() < min_n:
            continue
        s1 = s[ok]
        r1 = r[ok]
        if s1.std(ddof=1) == 0 or r1.std(ddof=1) == 0:
            continue
        ics[d] = float(s1.corr(r1))
    return pd.Series(ics, dtype="float64").sort_index()


def nw_t(x: pd.Series, lags: int = 6) -> float:
    """Newey-West t 值. 滞后乘积必须用 numpy 数组, 否则 index 对齐会退化成平方."""
    a = np.asarray(x.dropna().to_numpy(), dtype="float64")
    n = len(a)
    if n < 20:
        return float("nan")
    e = a - a.mean()
    g0 = float(e @ e) / n
    v = g0
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        v += 2.0 * w * (float(e[k:] @ e[:-k]) / n)
    if v <= 0:
        return float("nan")
    return float(a.mean() / np.sqrt(v / n))


def main() -> int:
    eng = SignalEngine()
    close = eng.close
    ret = eng.ret
    log(f"面板: {close.shape[0]} 交易日 x {close.shape[1]} 品种, "
        f"{close.index.min().date()} ~ {close.index.max().date()}")
    log(f"品种池: {len(eng.universe)} 个")

    # ---------- 1. 面板合理性 ----------
    log("")
    log("=" * 100)
    log("1. 面板合理性: 各品种年化收益 / 波动 (复权错误会表现为收益爆炸或极端值)")
    log("=" * 100)
    ann = ((close.iloc[-1] / close.iloc[0]) ** (TRADING_DAYS / len(close))) - 1.0
    vol = ret.std(ddof=1) * np.sqrt(TRADING_DAYS)
    df = pd.DataFrame({"年化收益": ann, "年化波动": vol})
    df = df.sort_values("年化收益")
    log(df.to_string(float_format=lambda x: f"{x:>10.2%}"))

    # 等权买入持有
    ew = ret.mean(axis=1).fillna(0.0)
    log("")
    log(f"等权买入持有(全品种): 年化 {((1+ew).prod()**(TRADING_DAYS/len(ew))-1):.2%}, "
        f"波动 {ew.std(ddof=1)*np.sqrt(TRADING_DAYS):.2%}, "
        f"夏普 {((1+ew).prod()**(TRADING_DAYS/len(ew))-1)/(ew.std(ddof=1)*np.sqrt(TRADING_DAYS)):.2f}")
    ew2 = ret[eng.universe].mean(axis=1).fillna(0.0)
    log(f"等权买入持有(品种池):   年化 {((1+ew2).prod()**(TRADING_DAYS/len(ew2))-1):.2%}, "
        f"波动 {ew2.std(ddof=1)*np.sqrt(TRADING_DAYS):.2%}")

    # ---------- 2. 换月跳变检查 ----------
    cont_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "futures_cn_1d", "panel", "continuous.csv")
    if os.path.exists(cont_path):
        cont = pd.read_csv(cont_path, parse_dates=["date"])
        rr, nr = [], []
        for st, g in cont.groupby("stem"):
            g = g.sort_values("date").reset_index(drop=True)
            rf = (g["contract"] != g["contract"].shift(1)).to_numpy()
            r = np.diff(np.log(g["adj_close"].to_numpy()))
            if len(r) == 0:
                continue
            at = rf[1:]
            rr.append(r[at])
            nr.append(r[~at])
        if rr:
            r1 = np.concatenate(rr)
            n1 = np.concatenate(nr)
            log("")
            log(f"换月自检: 换月日 std={r1.std()*100:.3f}% (max {np.abs(r1).max()*100:.2f}%), "
                f"非换月 std={n1.std()*100:.3f}%, 比值 {r1.std()/max(n1.std(),1e-9):.2f}")
            log(f"  换月日 |收益| > 5% 的比例: {(np.abs(r1) > 0.05).mean():.2%}  "
                f"(非换月: {(np.abs(n1) > 0.05).mean():.2%})")

    # ---------- 3. 各信号 IC ----------
    log("")
    log("=" * 100)
    log("2. 各子策略的截面 IC (信号 vs 次日收益)")
    log("   IC 均值 > 0 => 信号方向正确; < 0 => 符号反了, 需取负")
    log("=" * 100)
    sigs = eng.build_all()
    ic_rows = []
    for name, s in sigs.items():
        if s.empty:
            log(f"{name:24s} 空")
            continue
        ic = cross_section_ic(s, ret)
        if len(ic) < 50:
            log(f"{name:24s} 样本不足 ({len(ic)})")
            continue
        m, t = ic.mean(), nw_t(ic)
        ir = m / ic.std(ddof=1) * np.sqrt(252) if ic.std(ddof=1) > 0 else np.nan
        ic_rows.append({"信号": name, "IC均值": m, "ICIR": ir, "NW-t": t,
                        "IC>0占比": (ic > 0).mean(), "样本": len(ic)})
    if ic_rows:
        idf = pd.DataFrame(ic_rows).set_index("信号")
        log(idf.to_string(float_format=lambda x: f"{x:>8.4f}"))

    # ---------- 3b. 分年度 IC 稳健性 ----------
    # 单个全样本 IC 显著并不能说明信号稳健: 可能只是 1~2 个年份贡献的.
    # 逐年看每个信号的年度 IC 正负一致性.
    log("")
    log("=" * 110)
    log("3b. 分年度 IC(正号年份占比 > 70% 才算方向稳健)")
    log("=" * 110)
    yearly_rows = []
    for name, s in sigs.items():
        if s.empty:
            continue
        ic = cross_section_ic(s, ret)
        if len(ic) < 100:
            continue
        yr = ic.groupby(ic.index.year).mean()
        pos_ratio = (yr > 0).mean()
        yearly_rows.append({
            "信号": name,
            "年度数": len(yr),
            "正号年占比": pos_ratio,
            "年度IC均值": yr.mean(),
            "最差年": yr.min(), "最好年": yr.max(),
            "方向稳健": "是" if pos_ratio >= 0.7 else "否",
        })
    if yearly_rows:
        ydf = pd.DataFrame(yearly_rows).set_index("信号")
        log(ydf.to_string(float_format=lambda x: f"{x:>8.4f}"))
        log("")
        log("  年度 IC 序列:")
        for name, s in sigs.items():
            if s.empty:
                continue
            ic = cross_section_ic(s, ret)
            if len(ic) < 100:
                continue
            yr = ic.groupby(ic.index.year).mean()
            log(f"    {name:22s} " + " ".join(f"{y}:{v:+.3f}" for y, v in yr.items()))

    # ---------- 4. 族级 IC ----------
    log("")
    log("族级 IC (族内子策略等权合成):")
    fam_map = {
        "trend": ["trend_tsmom", "trend_xsmom", "trend_breakout", "trend_multiperiod"],
        "skew": ["skew_realized", "skew_max"],
        "basis": ["basis_roll_yield", "basis_term_slope", "basis_roll_momentum"],
    }
    for fam, ms in fam_map.items():
        mats = [sigs[m].reindex_like(close).fillna(0.0) for m in ms
                if m in sigs and not sigs[m].empty]
        if not mats:
            continue
        comp = sum(mats) / len(mats)
        ic = cross_section_ic(comp, ret)
        if len(ic) < 50:
            continue
        log(f"  {fam:8s} IC均值={ic.mean():>7.4f}  ICIR={ic.mean()/max(ic.std(ddof=1),1e-9)*np.sqrt(252):>7.3f}  "
            f"NW-t={nw_t(ic):>6.2f}  样本={len(ic)}")

    # ---------- 5. 展期收益率符号核对 ----------
    log("")
    log("=" * 100)
    log("3. 展期收益率符号核对")
    log("=" * 100)
    ry = eng.roll_yield
    log(f"展期收益率(近月=到期最近, 远月=次近月): 均值 {ry.stack().mean():.4f}, "
        f"中位数 {ry.stack().median():.4f}, 正值占比 {(ry.stack() > 0).mean():.1%}")
    log("  定义 y = ln(F_far/F_near) * 365/days")
    log("  y < 0 => 远月贴水(backwardation), 做多头持有一段时间可赚 carry")
    log("  => 若希望'做多正 carry', 信号应取 -y")
    # 检验: carry 高的品种未来收益是否更低
    ry_rank = ry.rank(axis=1, pct=True)
    ic_ry = cross_section_ic(ry_rank, ret)
    ic_nry = cross_section_ic(-ry_rank, ret)
    log(f"  IC(+y)  = {ic_ry.mean():>7.4f}  (NW-t={nw_t(ic_ry):>6.2f})")
    log(f"  IC(-y)  = {ic_nry.mean():>7.4f}  (NW-t={nw_t(-ic_nry):>6.2f})")

    # ---------- 6. 期限结构斜率 ----------
    ts = eng.term_slope
    if not ts.empty:
        ts_rank = ts.rank(axis=1, pct=True)
        log(f"  斜率 IC(+slope) = {cross_section_ic(ts_rank, ret).mean():>7.4f}")
        log(f"  斜率 IC(-slope) = {cross_section_ic(-ts_rank, ret).mean():>7.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

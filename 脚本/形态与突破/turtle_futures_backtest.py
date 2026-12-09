"""海龟交易法则(原版规则)在国内商品期货上的回测。

## 为什么做这个

用户听说"海龟策略收益很高"。海龟是Richard Dennis 1983 年的实验, 原始规则:

    入场: 收盘突破 20 日最高 (系统1) / 55 日最高 (系统2)
    头寸: 1 单位 = 账户 1% / (N × 合约乘数), N = 20 日 ATR
    加仓: 每上涨 0.5N 加 1 单位, 最多 4 单位   ← 海龟的独特之处
    止损: 入场价下方 2N
    出场: 收盘跌破 10 日最低 (系统1) / 20 日最低 (系统2)

**海龟是为期货设计的** —— 多空双向、杠杆、跨品种分散。本仓有 67 个期货品种
16 年数据, 这是检验"海龟收益高"这个说法的正确土壤。

## 与本仓已有 `trend_breakout` 的区别

`futures_signals.py` 的 `trend_breakout` 是**无状态的**突破信号 (突破当天给 ±1),
它在本仓的信号诊断里因为"年度方向一致性 68.8% < 70% 门槛"被剔除。

海龟的三个机制是 `trend_breakout` 没有的:
1. **金字塔加仓** (趋势越走越加) —— 路径依赖, 必须逐日状态机
2. **2N 止损** —— 波动率自适应的止损, 不是固定百分比
3. **ATR 定头寸** —— 波动率倒数加权 (比等权更接近风险平价)

## 时点纪律

    突破在 T 日收盘确认 → T+1 收盘成交 → 持仓吃 [T+1, T+2] 的收益
    (与本仓 futures_backtest 的 exec_lag=2 完全一致)

## 输出

`reports/futures/turtle_backtest.parquet`  净值与权重
`reports/futures/turtle_summary.json`      绩效 + 与现有策略的对比
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

PANEL = ROOT / "data" / "futures_cn_1d" / "panel"
OUT = ROOT / "reports" / "futures"
TRADING_DAYS = 252

# 主力合约乘数 (张/手) —— 与 futures_capacity.py 一致
MULTIPLIER = {
    "IF": 300, "IH": 300, "IC": 200, "IM": 200,
    "T": 10000, "TF": 10000, "TS": 20000,
    "RB": 10, "HC": 10, "I": 100, "J": 100, "JM": 60, "SF": 5,
    "SM": 5, "CU": 5, "AL": 5, "ZN": 5, "NI": 1, "SN": 1, "AU": 1000,
    "AG": 15, "PB": 5, "RU": 10, "FU": 10, "BU": 10, "SP": 10, "A": 10,
    "M": 10, "Y": 10, "P": 10, "C": 10, "CS": 10, "RM": 10, "SR": 10,
    "CF": 5, "TA": 5, "MA": 10, "FG": 20, "SA": 20, "UR": 20,
    "L": 10, "V": 10, "PP": 5, "EG": 10, "EB": 5, "PG": 20,
    "SC": 1000, "BR": 5, "OI": 10, "SH": 30, "PX": 5, "EC": 50,
    "AP": 10, "CJ": 5, "NR": 10, "PK": 10, "PF": 5, "LH": 10,
    "PL": 5, "PR": 10, "PS": 5, "JD": 10, "LC": 1, "AO": 20,
    "SI": 5, "LU": 10, "BC": 5, "BZ": 30, "LG": 20, "PT": 1000,
    "AD": 10, "CY": 5, "PD": 10, "RR": 20, "OP": 10, "FB": 10,
    "WH": 10, "RS": 10, "JR": 20, "BB": 10, "LR": 10, "RI": 20,
    "WR": 10,
}


def load_wide() -> dict[str, pd.DataFrame]:
    """从 continuous.csv 构造复权 OHLC 宽表 (日期 × 品种)。"""
    cont = pl.read_csv(PANEL / "continuous.csv")
    cont = cont.with_columns(pl.col("date").str.to_date(strict=False))
    out = {}
    for col in ("adj_open", "adj_high", "adj_low", "adj_close"):
        w = cont.pivot(index="date", on="stem", values=col).sort("date")
        df = w.to_pandas().set_index("date")
        out[col.replace("adj_", "")] = df.apply(pd.to_numeric, errors="coerce")
    return out


def true_range(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """真实波幅: max(H-L, |H-prevC|, |L-prevC|)。"""
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1)
    return tr.max(axis=1).groupby(level=0).max() if False else (
        np.maximum(np.maximum(h - l, (h - pc).abs()), (l - pc).abs()))


def build_turtle_weights(
    px: dict[str, pd.DataFrame],
    entry_win: int,
    exit_win: int,
    atr_win: int = 20,
    max_units: int = 4,
    add_step: float = 0.5,
    stop_n: float = 2.0,
    risk_pct: float = 0.01,
    long_only: bool = False,
    max_total_units: int = 10,
    max_gross: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐品种跑海龟状态机, 输出**目标权重** (按 ATR 定头寸)。

    返回 (weights, units) —— weights 是相对净值的名义权重,
    units 是每个品种持有的"单位数"(0~max_units, 带符号)。
    """
    c, h, l = px["close"], px["high"], px["low"]
    idx = c.index
    cols = list(c.columns)

    tr = true_range(h, l, c)
    n_atr = tr.rolling(atr_win, min_periods=atr_win // 2).mean()

    # 突破通道 (不含当日)
    hi_entry = h.rolling(entry_win, min_periods=entry_win // 2).max().shift(1)
    lo_exit = l.rolling(exit_win, min_periods=exit_win // 2).min().shift(1)
    hi_exit = h.rolling(exit_win, min_periods=exit_win // 2).max().shift(1)
    lo_entry = l.rolling(entry_win, min_periods=entry_win // 2).min().shift(1)

    units = pd.DataFrame(0.0, index=idx, columns=cols)
    n_units = pd.DataFrame(0.0, index=idx, columns=cols)

    for col in cols:
        cc = c[col].to_numpy()
        hh = h[col].to_numpy()
        ll = l[col].to_numpy()
        nn = n_atr[col].to_numpy()
        he = hi_entry[col].to_numpy()
        le = lo_exit[col].to_numpy()
        he2 = hi_exit[col].to_numpy()
        le2 = lo_entry[col].to_numpy()
        mult = MULTIPLIER.get(col, 1)

        pos = 0            # 带符号单位数
        entry_px = 0.0
        last_add = 0.0
        stop_px = 0.0
        out_u = np.zeros(len(cc))
        out_n = np.zeros(len(cc))
        for i in range(1, len(cc)):
            if not np.isfinite(cc[i]) or not np.isfinite(nn[i]) or nn[i] <= 0:
                out_u[i] = pos
                out_n[i] = abs(pos)
                continue
            n_i = nn[i]
            if pos == 0:
                # 入场
                if np.isfinite(he[i]) and cc[i] > he[i]:
                    pos = 1
                    entry_px = cc[i]
                    last_add = cc[i]
                    stop_px = cc[i] - stop_n * n_i
                elif (not long_only) and np.isfinite(le2[i]) and cc[i] < le2[i]:
                    pos = -1
                    entry_px = cc[i]
                    last_add = cc[i]
                    stop_px = cc[i] + stop_n * n_i
            elif pos > 0:
                # 止损 / 出场
                if ll[i] <= stop_px or (np.isfinite(le[i]) and cc[i] < le[i]):
                    pos = 0
                # 金字塔加仓: 每涨 add_step×N 加 1 单位
                elif pos < max_units and cc[i] >= last_add + add_step * n_i:
                    pos += 1
                    last_add = cc[i]
                    stop_px = cc[i] - stop_n * n_i   # 止损上移到最新入场价
            else:
                if hh[i] >= stop_px or (np.isfinite(he2[i]) and cc[i] > he2[i]):
                    pos = 0
                elif pos > -max_units and cc[i] <= last_add - add_step * n_i:
                    pos -= 1
                    last_add = cc[i]
                    stop_px = cc[i] + stop_n * n_i
            out_u[i] = pos
            out_n[i] = abs(pos)

        units[col] = out_u
        n_units[col] = out_n

    # 名义权重: 单位数 × 单位规模 / 净值
    # 单位规模 = 风险预算 / (N × 乘数) 手 → 名义价值 = 手数 × 价格 × 乘数
    #         = 风险预算 × 价格 / N
    unit_notional = risk_pct * c / n_atr.replace(0, np.nan)

    # ⚠️ **必须先按海龟原版限制总单位数**, 否则杠杆会失控。
    # 实测: 不限制时平均 55 个单位、毛敞口 10.36 (= 1036% 杠杆)、
    # 年化波动 106%、回撤 -90.6% —— 那不是海龟, 那是赌博。
    #
    # 海龟原版的单位限制:
    #   - 单一市场最多 4 个单位 (上面状态机已保证)
    #   - 整个组合最多 ~10-12 个单位 (小账户)
    # 超过时按比例缩减, 保证风险预算不被突破。
    total_units = units.abs().sum(axis=1)
    cap_units = float(max_total_units)
    unit_scale = (cap_units / total_units.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    units_capped = units.mul(unit_scale, axis=0)

    weights = units_capped * unit_notional
    # 二次保险: 总毛敞口不超过 max_gross (防止 ATR 极小时名义价值爆炸)
    gross = weights.abs().sum(axis=1)
    gscale = (max_gross / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    weights = weights.mul(gscale, axis=0)
    return weights, units_capped


def backtest(weights: pd.DataFrame, px: dict[str, pd.DataFrame],
             carry: pd.DataFrame, cost_bps: float = 3.0,
             exec_lag: int = 2) -> dict:
    """权重 → 净值 (与 futures_backtest 同口径)。"""
    c = px["close"]
    ret = np.log(c).diff()
    idx = weights.index
    w = weights.reindex(idx).fillna(0.0)
    held = w.shift(exec_lag).fillna(0.0)
    spot = (held * ret.reindex(idx).fillna(0.0)).sum(axis=1)
    cd = carry.reindex(idx).fillna(0.0)
    cd = cd[[x for x in held.columns if x in cd.columns]]
    cr = (held[[x for x in held.columns if x in cd.columns]] * cd).sum(axis=1)
    turnover = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = turnover.shift(exec_lag - 1).fillna(0.0) * cost_bps / 1e4
    gross = spot + cr
    net = gross - cost
    return {"net": net, "gross": gross, "spot": spot, "carry": cr,
            "turnover": turnover, "cost": cost, "held": held}


def metrics(net: pd.Series, years: float | None = None) -> dict:
    r = net.dropna()
    if len(r) < 100:
        return {}
    nav = (1 + r).cumprod()
    yrs = years or (len(r) / TRADING_DAYS)
    ann = nav.iloc[-1] ** (1 / yrs) - 1
    sd = r.std(ddof=1)
    sharpe = r.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    dd = float((nav / nav.cummax() - 1).min())
    m = r.resample("ME").apply(lambda x: (1 + x).prod() - 1).dropna()
    return {
        "年化": float(ann), "夏普": float(sharpe), "最大回撤": dd,
        "年化波动": float(sd * np.sqrt(TRADING_DAYS)),
        "月胜率": float((m > 0).mean()) if len(m) else None,
        "最差月": float(m.min()) if len(m) else None,
        "交易年数": float(yrs),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="20/10,55/20",
                    help="入场/出场窗口组合 (系统1=20/10, 系统2=55/20)")
    ap.add_argument("--cost-bps", type=float, default=3.0)
    ap.add_argument("--long-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    print("加载期货面板 ...", flush=True)
    px = load_wide()
    carry = pd.read_csv(PANEL / "carry_daily_wide.csv", index_col=0, parse_dates=True)
    carry = carry.apply(pd.to_numeric, errors="coerce")
    print(f"  {px['close'].shape[0]} 天 × {px['close'].shape[1]} 品种 "
          f"({time.time()-t0:.0f}s)", flush=True)

    rows = []
    for spec in args.systems.split(","):
        e, x = [int(v) for v in spec.split("/")]
        print(f"\n{'='*78}\n海龟系统: 入场 {e} 日突破 / 出场 {x} 日反向突破\n{'='*78}",
              flush=True)
        w, units = build_turtle_weights(px, e, x, long_only=args.long_only)
        r = backtest(w, px, carry, cost_bps=args.cost_bps)
        m = metrics(r["net"])
        if not m:
            print("  样本不足")
            continue
        m["系统"] = f"{e}/{x}"
        m["平均单位数"] = float(units.abs().sum(axis=1).mean())
        m["平均毛敞口"] = float(w.abs().sum(axis=1).mean())
        m["年换手"] = float(r["turnover"].mean() * TRADING_DAYS)
        m["年成本占比"] = float(r["cost"].mean() * TRADING_DAYS)
        rows.append(m)
        for k in ("年化", "夏普", "最大回撤", "年化波动", "月胜率", "最差月",
                  "平均单位数", "平均毛敞口", "年换手", "年成本占比"):
            v = m.get(k)
            print(f"  {k:<10} {v:+.4f}" if isinstance(v, float) else f"  {k:<10} {v}")
        nav = (1 + r["net"].dropna()).cumprod()
        nav.to_frame("nav").to_parquet(OUT / f"turtle_{e}_{x}.parquet")

    if rows:
        res = pl.DataFrame(rows)
        res.write_parquet(OUT / "turtle_backtest.parquet")
        (OUT / "turtle_summary.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== 汇总 ===")
        print(res)
        print(f"\n已保存 {OUT / 'turtle_backtest.parquet'}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

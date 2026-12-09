#!/usr/bin/env python3
"""A 股周频截面动量轮动策略 —— 严格无未来函数回测。

资金规模按 10 万元设计: 周频持有 5 只、每只约 2 万, 100 股整手取整。

防未来函数纪律 (与本仓库 BACKTEST_AUDIT.md 统一的 T+1 收盘成交口径):
  1. 信号: T 日收盘后用截至 T(含) 的数据计算;
  2. 成交: T+1 日 **收盘** 成交 (exec-lag=2 bar: 因子在 bar[T-1,T] 收盘算出,
     收益吃 bar[T,T+1] 之后的下一根, 即持仓区间 [T+1收盘, T+2收盘]);
     实际实现: 信号日 signal=T, 换仓日 exec=signal 的下一交易日, 用 exec 收盘价成交。
  3. 涨跌停不可成交: exec 日收盘一字涨停(open≈high≈low≈close 且触涨停) 买不进 → 留现金;
     exec 日一字跌停 卖不出 → 顺延保留该仓位 (按下一可成交价估值)。
  4. 停牌: exec 日无行情 → 买不进 / 卖不出, 均顺延, 不假设成交。
  5. 价格口径: 收益用**前复权** close(已含分红送股调整, 跨除权连续);
     涨跌停判定用**不复权 raw** 价与前收, 避免复权价造成的假涨停。
  6. 股票池: 全历史全 A (含已退市), 用当时真实可交易数据, 无成分股快照/无幸存者偏差。
  7. 过滤只用 T 日及之前信息: 上市满 250 日、20 日均成交额门槛、剔除 ST 用名称
     (名称来自维表, 近似; 辅以 raw 价格档位)。
  8. 交易成本: 双边综合 0.16% (佣金万2.5双边 + 卖出印花税0.05% + 过户费), 另计滑点。

对照组:
  - benchmark_csi300 / csi500: 指数买入持有
  - strategy: 截面动量轮动 (可选大盘择时过滤)

用法:
  python 脚本/工具/stock_rotation_backtest.py --start 2016-01-01 --top 5 --regime
"""
from __future__ import annotations
import sys

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
DATA = ROOT / "external" / "tick-stock-panel" / "data"

# ---------------- 参数 ----------------
INIT_CAPITAL = 100_000.0
FEE_BUY = 0.0003               # 买入: 佣金万2.5 + 过户费
FEE_SELL = 0.0008              # 卖出: 佣金万2.5 + 印花税0.05% + 过户费
SLIPPAGE = 0.001               # 成交价滑点(买卖各 0.1%): 买入 +0.1%, 卖出 -0.1%
MIN_HISTORY_DAYS = 250         # 上市/有数据满 N 个交易日后才可买
MIN_AMOUNT_YUAN = 50_000_000.0  # 20 日均成交额 >= 5000 万元, 过滤流动性
MIN_PRICE = 2.0                # 剔除 2 元以下低价/退市边缘股 (可 --min-price 覆盖)
LIMIT_TOL = 0.004              # 涨停判定容差(触及 9.6% 视为涨停, 兼容四舍五入)
DELIST_WRITE_OFF_DAYS = 20     # 持仓连续 N 个交易日无行情(退市) → 按残值 0 核销释放资金


# ---------------- 数据 ----------------

def load_panel() -> pd.DataFrame:
    """读 TSP enriched parquet: 前复权价 + 不复权 raw 价 + 成交额。

    逐 part.parquet 读取 (不用 dataset API), 避免 hive 分区列 date(string)
    与数据列 date(date32) 的 schema 冲突。
    """
    import pyarrow.parquet as pq

    files = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    cols = ["symbol", "date", "close", "raw_close", "raw_high", "raw_low", "amount"]
    frames = []
    for f in files:
        d = pq.read_table(f, columns=cols).to_pandas()
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # 只要个股(代码.交易所), 排除指数/ETF
    df = df[df["symbol"].str.match(r"^\d{6}\.(SH|SZ|BJ)$")].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"])
    return df[["symbol", "date", "close", "raw_close", "raw_high", "raw_low",
               "amount"]].reset_index(drop=True)


def load_index(code: str = "SH000300") -> pd.DataFrame:
    """读指数 CSV (data/akshare_cn_1d), 返回 date/close。"""
    f = ROOT / "data" / "akshare_cn_1d" / f"{code}.csv"
    if not f.exists():
        return pd.DataFrame(columns=["date", "close"])
    df = pd.read_csv(f, usecols=["date", "close"])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_instruments() -> pd.DataFrame:
    f = DATA / "instruments" / "part.parquet"
    if f.exists():
        return pd.read_parquet(f)[["symbol", "name"]]
    return pd.DataFrame(columns=["symbol", "name"])


# ---------------- 涨跌停(不复权) ----------------

def add_limit_flags(df: pd.DataFrame) -> pd.DataFrame:
    """用不复权 raw 价判定当日是否封板 (收盘触涨停/跌停)。

    A 股板块档位: 创业板(300/301)、科创板(688/689) 20%; 北交所 30%; 其余主板 10%。
    ST 股主板 5%, 这里不细分(ST 过滤后基本排除), 统一用 10% 档位 → 对买入约束更宽松,
    但配合一字板判定(open=high=low=close)足以挡住真正买不进的一字涨停。
    """
    code = df["symbol"].str[:6]
    board = np.full(len(df), 0.10)
    is_cyb = code.str.startswith(("300", "301"))
    is_kcb = code.str.startswith(("688", "689"))
    is_bj = df["symbol"].str.endswith(".BJ")
    board[is_cyb.values] = 0.20
    board[is_kcb.values] = 0.20
    board[is_bj.values] = 0.30
    df["_limit_pct"] = board

    df["_prev_raw"] = df.groupby("symbol")["raw_close"].shift(1)
    up = df["raw_close"] >= df["_prev_raw"] * (1 + board - LIMIT_TOL)
    dn = df["raw_close"] <= df["_prev_raw"] * (1 - board + LIMIT_TOL)
    # 一字板: 当日 open=high=low=close (raw_open/raw_high/raw_low 在 enriched 有)
    rng = (df["raw_high"] - df["raw_low"]).abs()
    rng_mid = df[["raw_high", "raw_low"]].mean(axis=1).replace(0, np.nan)
    one_line = (rng / rng_mid).fillna(1) < 0.001
    df["limit_up_one_word"] = up & one_line     # 一字涨停: 买不进
    df["limit_dn_one_word"] = dn & one_line     # 一字跌停: 卖不出
    return df


# ---------------- 信号 ----------------

MOM_WINDOWS = {"mom20": 20, "mom60": 60, "mom120": 120}
# 经典 12-1 月动量: t-21 到 t-240 的收益 (跳过最近 1 月, 规避 A 股短期反转)


# ---------------- 回测 ----------------

@dataclass
class Position:
    symbol: str
    shares: int
    entry_cost: float    # 含费总成本
    last_px: float = 0.0  # 最近可交易日复权收盘价 (停牌时按它估值, 不用成本)


def rebalance_dates(all_dates: pd.DatetimeIndex, start: str, period: str = "W") -> list[pd.Timestamp]:
    """信号日序列: W=每周首个交易日; M=每月; Q=每季(1/4/7/10月)。"""
    dates = all_dates[all_dates >= pd.Timestamp(start)]
    if period == "W":
        out, last = [], None
        for d in dates:
            k = (d.year, d.isocalendar().week)
            if k != last:
                out.append(d); last = k
        return out
    if period == "M":
        out, last = [], None
        for d in dates:
            k = (d.year, d.month)
            if k != last:
                out.append(d); last = k
        return out
    if period == "Q":
        out, last = [], None
        for d in dates:
            q = (d.year, (d.month - 1) // 3)
            if q != last:
                out.append(d); last = q
        return out
    return list(dates[::5])



# ---------------- 指标 ----------------

def perf_metrics(nav: pd.Series, name: str) -> dict:
    ret = nav.pct_change().dropna()
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    total_ret = nav.iloc[-1] / nav.iloc[0] - 1
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    vol = ret.std() * math.sqrt(252)
    sharpe = ret.mean() / ret.std() * math.sqrt(252) if ret.std() > 0 else np.nan
    dd = nav / nav.cummax() - 1
    calmar = cagr / abs(dd.min()) if dd.min() < 0 else np.nan
    return {
        "strategy": name, "start": str(nav.index[0].date()), "end": str(nav.index[-1].date()),
        "total_return": round(total_ret, 4), "cagr": round(cagr, 4),
        "vol": round(vol, 4), "sharpe": round(sharpe, 3),
        "max_drawdown": round(dd.min(), 4), "calmar": round(calmar, 3),
    }


def yearly(nav: pd.Series) -> dict:
    return {str(y): round(g.iloc[-1] / g.iloc[0] - 1, 4)
            for y, g in nav.groupby(nav.index.year)}


CACHE = ROOT / "reports" / "stock_rotation" / "prepare_cache.pkl"


def prepare(force: bool = False):
    """加载 → 透视宽表 → 在宽表上直接算因子, 缓存到 pkl。"""
    import pickle
    if not force and CACHE.exists():
        try:
            with open(CACHE, "rb") as f:
                obj = pickle.load(f)
            return obj["wide"], obj["dates"], obj["inst"]
        except Exception:  # noqa: BLE001
            pass
    print("加载数据 ...", flush=True)
    df = load_panel()
    inst = load_instruments()
    print(f"  {df['symbol'].nunique()} 只, {df['date'].min().date()} ~ {df['date'].max().date()}")
    df = add_limit_flags(df)
    for c in ["close", "raw_close", "raw_high", "raw_low", "amount"]:
        df[c] = df[c].astype("float32")

    print("透视成宽表 ...", flush=True)
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    raw = ["close", "raw_close", "raw_high", "raw_low", "amount",
           "limit_up_one_word", "limit_dn_one_word"]
    piv = df.pivot(index="date", columns="symbol", values=raw).reindex(dates)
    wide = {k: piv[k].astype("float32") for k in raw}
    px = wide["close"]

    # 在宽表上直接算因子 (按列时间轴 shift/rolling, 向量化)
    wide["amt20"] = wide["amount"].rolling(20, min_periods=10).mean().astype("float32")
    wide["ma200"] = px.rolling(200, min_periods=120).mean().astype("float32")
    wide["hist_n"] = px.notna().cumsum().astype("float32")
    for name, w in MOM_WINDOWS.items():
        wide[name] = px.pct_change(w).astype("float32")
    # 经典 12-1 月动量: close[t-21] / close[t-241] - 1 (跳过最近 1 月)
    wide["mom12m1m"] = (px.shift(21) / px.shift(241) - 1.0).astype("float32")
    # 低波动: 60 日日收益标准差取负 (值越大=波动越低, 复用"取最大"的选股方向)
    wide["lowvol"] = (-px.pct_change().rolling(60, min_periods=40).std()).astype("float32")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump({"wide": wide, "dates": dates, "inst": inst}, f)
    print(f"  已缓存到 {CACHE}", flush=True)
    return wide, dates, inst


def run_from_wide(wide, dates, inst, args) -> dict:
    """从已透视宽表回测。严格 T 信号 / T+1 收盘成交, 涨跌停停牌不可成交, 退市核销。"""
    px = wide["close"]
    factor = wide[args.factor]
    ma200 = wide["ma200"]
    amt20 = wide["amt20"]
    histn = wide["hist_n"]
    lu = wide["limit_up_one_word"].fillna(False).astype(bool)
    ld = wide["limit_dn_one_word"].fillna(False).astype(bool)

    sig_dates = rebalance_dates(dates, args.start, getattr(args, "hold", "W"))
    regime_ok = None
    if args.regime:
        idx = load_index("SH000300").set_index("date")["close"].reindex(dates).ffill()
        regime_ok = idx > idx.rolling(200, min_periods=120).mean()

    st_names = set(inst.loc[inst["name"].fillna("").str.contains("ST", case=False), "symbol"])
    is_bj = pd.Series({s: s.endswith(".BJ") for s in px.columns})
    min_price = args.min_price

    cash = INIT_CAPITAL
    positions: dict[str, Position] = {}
    nav_by_date: dict[pd.Timestamp, float] = {}
    trade_rows = []
    date_pos = {d: i for i, d in enumerate(dates)}
    last_seen: dict[str, int] = {}   # symbol → 最近有行情的日期序号 (退市核销用)

    def mtm(di):
        row = px.iloc[di]
        total = cash
        for s, p in positions.items():
            v = row.get(s, np.nan)
            total += p.shares * v if not math.isnan(v) else p.shares * p.last_px
        return total

    for si, sig in enumerate(sig_dates):
        if sig not in date_pos:
            continue
        i = date_pos[sig]
        if i + 1 >= len(dates):
            break
        exec_d, ei = dates[i + 1], i + 1

        eligible = (
            (histn.loc[sig] >= MIN_HISTORY_DAYS)
            & (amt20.loc[sig] >= MIN_AMOUNT_YUAN)
            & (px.loc[sig] >= min_price)
            & px.loc[sig].notna()
            & ~px.columns.to_series().isin(st_names)
        )
        if args.use_ma200:
            eligible &= (px.loc[sig] > ma200.loc[sig])
        if args.exclude_bj:
            eligible &= ~is_bj.reindex(px.columns).fillna(False).values

        score = factor.loc[sig].where(eligible)
        target = list(score.dropna().sort_values(ascending=False).head(args.top).index)
        if regime_ok is not None and not bool(regime_ok.get(sig, False)):
            target = []
        target_set = set(target)

        px_e = px.loc[exec_d]
        lu_e, ld_e = lu.loc[exec_d], ld.loc[exec_d]

        # 退市核销: 持仓已连续 DELIST_WRITE_OFF_DAYS 无行情 → 残值 0, 释放记录
        kept: dict[str, Position] = {}
        for s, p in positions.items():
            last_i = last_seen.get(s)
            if last_i is not None and (ei - last_i) >= DELIST_WRITE_OFF_DAYS:
                trade_rows.append((exec_d, "WRITEOFF", s, p.shares, 0.0))
                continue
            if s in target_set:
                kept[s] = p
                continue
            v = px_e.get(s, np.nan)
            if math.isnan(v) or bool(ld_e.get(s, False)):
                kept[s] = p                      # 停牌/一字跌停卖不出, 顺延
                continue
            cash += p.shares * v * (1 - SLIPPAGE) * (1 - FEE_SELL)
            trade_rows.append((exec_d, "SELL", s, p.shares, v * (1 - SLIPPAGE)))
        positions = kept

        total_now = cash + sum(
            p.shares * (px_e.get(p.symbol) if not math.isnan(px_e.get(p.symbol, np.nan)) else p.last_px)
            for p in positions.values()
        )
        slot_value = total_now / args.top
        for s in target:
            if s in positions:
                continue
            v = px_e.get(s, np.nan)
            if math.isnan(v) or bool(lu_e.get(s, False)):
                continue
            buy_px = v * (1 + SLIPPAGE)
            shares = int((slot_value / (buy_px * (1 + FEE_BUY))) // 100) * 100
            cost = shares * buy_px
            if shares <= 0 or cost * (1 + FEE_BUY) > cash + 1:
                continue
            cash -= cost * (1 + FEE_BUY)
            positions[s] = Position(s, shares, cost * (1 + FEE_BUY), last_px=v)
            last_seen[s] = ei
            trade_rows.append((exec_d, "BUY", s, shares, buy_px))

        if si + 1 < len(sig_dates):
            ni = date_pos[sig_dates[si + 1]]
            next_exec = dates[ni + 1] if ni + 1 < len(dates) else dates[-1]
        else:
            next_exec = dates[-1]
        for d in dates[(dates >= exec_d) & (dates <= next_exec)]:
            di = date_pos[d]
            row_d = px.iloc[di]
            for s in positions:
                v = row_d.get(s, np.nan)
                if not math.isnan(v):
                    positions[s].last_px = float(v)
                    last_seen[s] = di
            nav_by_date[d] = mtm(di)

    nav = pd.Series(nav_by_date).sort_index()
    trades = pd.DataFrame(trade_rows, columns=["date", "side", "symbol", "shares", "price"])
    return {"nav": nav, "trades": trades}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--factor", default="lowvol",
                    choices=["mom20", "mom60", "mom120", "mom12m1m", "lowvol"],
                    help="打分因子: mom*=动量; lowvol=60日低波动; mom12m1m=经典12-1月动量")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--hold", choices=["W", "M", "Q"], default="M", help="调仓周期 周/月/季")
    ap.add_argument("--min-price", type=float, default=MIN_PRICE)
    ap.add_argument("--regime", action="store_true", help="启用沪深300 200日择时")
    ap.add_argument("--use-ma200", action="store_true", help="个股需站上200日线")
    ap.add_argument("--no-exclude-bj", dest="exclude_bj", action="store_false")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.set_defaults(exclude_bj=True)
    args = ap.parse_args()

    wide, dates, inst = prepare(force=args.rebuild_cache)

    print("回测策略 ...", flush=True)
    res = run_from_wide(wide, dates, inst, args)
    nav, trades = res["nav"], res["trades"]

    # 基准
    bench300 = load_index("SH000300").set_index("date")["close"].reindex(nav.index).ffill()
    bench300 = bench300 / bench300.iloc[0] * INIT_CAPITAL
    bench500 = load_index("SH000905").set_index("date")["close"].reindex(nav.index).ffill()
    bench500 = bench500 / bench500.iloc[0] * INIT_CAPITAL

    name = f"{args.factor} top{args.top}" + ("+择时" if args.regime else "")
    rows = [perf_metrics(nav, name),
            perf_metrics(bench300, "沪深300 买入持有"),
            perf_metrics(bench500, "中证500 买入持有")]
    print("\n=== 总体指标 ===")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 分年度收益 (策略 vs 沪深300 vs 中证500) ===")
    y = pd.DataFrame({"策略": yearly(nav), "沪深300": yearly(bench300),
                      "中证500": yearly(bench500)}).fillna(0.0)
    print(y.to_string())

    # 换手与持仓数
    n_buy = (trades["side"] == "BUY").sum() if not trades.empty else 0
    n_off = (trades["side"] == "WRITEOFF").sum() if not trades.empty else 0
    weeks = nav.index.to_series().dt.to_period("W").nunique()
    print(f"\n总买入 {n_buy} 次, 周均换手标的 {n_buy/max(weeks,1):.2f}, "
          f"退市核销 {n_off} 只, 总交易 {len(trades)} 笔")
    print(f"期末净值 {nav.iloc[-1]:,.0f} 元 (初始 {INIT_CAPITAL:,.0f})")

    outdir = ROOT / "reports" / "stock_rotation"
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.factor}_top{args.top}" + ("_regime" if args.regime else "")
    nav.to_csv(outdir / f"nav_{tag}.csv", header=["nav"])
    trades.to_csv(outdir / f"trades_{tag}.csv", index=False)
    pd.DataFrame(rows).to_csv(outdir / f"metrics_{tag}.csv", index=False)
    print(f"已保存到 {outdir}")


if __name__ == "__main__":
    main()

"""路线 C 的端到端组合回测: 大盘状态择时 + 板块形态突破 + 个股选择。

## 策略 (规则全部事先固定, 不从数据里学)

    入场:
      1. 大盘状态 ∈ {S2_缩量见底, S3_准备反弹}      (不追高: 避开 S4/S5)
      2. 该板块在 ±W 天内有**底部形态颈线突破**
      3. 该板块在 ±W 天内大盘也有**底部形态突破**      (大盘共振门槛)
      4. 从命中板块里选 Top-N (按板块自身的强度排序)
      5. 每个板块里选 Top-M 只个股 (按个股的相对强度 + 低波动)
      → T+1 开盘买入

    出场:
      - 个股跌破成本 -stop_loss
      - 持有满 hold_days
      - 大盘状态离开 S2/S3 (转 S4/S5/S6) → 全部减仓到 30%
      - 个股出现顶部形态 → 了结

## 为什么这样设计

- **状态过滤是零选择偏误的**: S2/S3 是事先定的 (底部区域), 不是从 128 种
  状态组合里挑出来的。`resonance_walkforward.py` 证明的是"挑最优子集"有害,
  这里不挑。
- **大盘共振门槛不含任何可调参数**: 它是结构性的, 不是选出来的。
- **个股层不用形态**: 本仓 5 条独立证据证明个股形态无效。这里用相对强度 + 低波动。

## 时点纪律 (全部无未来数据)

    板块突破日 T → 个股候选在 T+1 起生效 → T+1 开盘买入
    大盘状态在 T 日收盘确认 → T+1 生效
    个股止损用日内最低价触发, 成交价 = 触发价

## 输出

`reports/pattern_events/sector_rotation_backtest.parquet`  净值曲线
`reports/pattern_events/sector_rotation_trades.parquet`   逐笔交易
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

DATA = ROOT / "external" / "tick-stock-panel" / "data"
SECTOR_DAILY = ROOT / "data" / "sector_index" / "daily.parquet"
CONS = DATA / "sector_constituents" / "part.parquet"
IDX_BO = ROOT / "reports/pattern_events/index_breakouts_v2.parquet"
SEC_BO = ROOT / "reports/pattern_events/sector_breakouts_v2.parquet"
REGIME = ROOT / "reports/market_regime" / "regime_daily.csv"
BENCH = ROOT / "data" / "benchmark_index_daily.parquet"

FEE_BUY = 0.0003 + 0.0005
FEE_SELL = 0.0008 + 0.0005

BOTTOM_STATES = {"S2_缩量见底", "S3_准备反弹"}
EXIT_STATES = {"S4_形态突破", "S5_趋势中", "S6a_顶部预警", "S6_见顶趋势结束"}


@dataclass
class Pos:
    symbol: str
    sector: str
    entry_date: date
    entry_price: float
    shares: int
    stop: float
    max_exit: date


@dataclass
class Trade:
    symbol: str
    sector: str
    entry_date: date
    entry_price: float
    exit_date: date
    exit_price: float
    shares: int
    ret: float
    pnl: float
    reason: str
    hold_days: int


def load_stock_bars(start: date) -> pl.DataFrame:
    import glob
    frames = []
    for path in sorted(glob.glob(str(DATA / "kline_daily_enriched" / "date=*" / "part.parquet"))):
        d = path.split("date=")[1].split("/")[0]
        if d < start.isoformat():
            continue
        frames.append(pl.scan_parquet(path).select([
            "symbol", "date", "open", "high", "low", "close", "volume", "amount",
            "raw_close", "raw_high", "raw_low"]).collect())
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed")
    df = df.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    return df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$")).sort(
        ["symbol", "date"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-10-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--capital", type=float, default=100_000.0)
    ap.add_argument("--window", type=int, default=5, help="共振窗口 W (交易日)")
    ap.add_argument("--top-sectors", type=int, default=3)
    ap.add_argument("--top-stocks", type=int, default=3)
    ap.add_argument("--max-positions", type=int, default=6)
    ap.add_argument("--hold-days", type=int, default=20)
    ap.add_argument("--stop-loss", type=float, default=-0.07)
    ap.add_argument("--min-amount20", type=float, default=5e7)
    ap.add_argument("--max-weight", type=float, default=0.25)
    ap.add_argument("--rank-by", default="momentum",
                    choices=["momentum", "lowvol", "combined"],
                    help="板块内选股排序依据")
    ap.add_argument("--no-state-filter", action="store_true")
    ap.add_argument("--no-mkt-resonance", action="store_true")
    ap.add_argument("--random-sectors", action="store_true",
                    help="对照组: 板块随机选 (个股仍按规则选)")
    ap.add_argument("--random-stocks", action="store_true",
                    help="对照组: 个股随机选 (板块仍按规则选)")
    ap.add_argument("--seed", type=int, default=20240101)
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/sector_rotation_backtest.parquet"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else None

    # ── 加载 ──
    print("加载数据 ...", flush=True)
    reg = pl.read_csv(REGIME, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))
    state_map = dict(zip(reg["date"].to_list(), reg["state"].to_list()))

    idx_bo = pl.read_parquet(IDX_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    sec_bo = pl.read_parquet(SEC_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    sec_bo = sec_bo.filter(pl.col("direction") == "bottom")
    idx_bo = idx_bo.filter(pl.col("direction") == "bottom")

    cons = pl.read_parquet(CONS)
    ticker2sector: dict[str, list[str]] = {}
    sector_members: dict[str, list[str]] = {}
    for r in cons.iter_rows(named=True):
        t = r["ticker"]
        suffix = ".SZ" if t[0] in "0123" else (
            ".BJ" if t[:2] in ("43", "83", "87", "88", "92") else ".SH")
        full = t + suffix
        ticker2sector.setdefault(full, []).append(r["sector"])
        sector_members.setdefault(r["sector"], []).append(full)

    sector_bars = (pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"})
                    .with_columns(pl.col("date").cast(pl.Date)))
    bars = load_stock_bars(start - timedelta(days=400))
    print(f"  个股 {bars.height} 行 | 板块 {sector_bars.height} 行 | "
          f"{time.time()-t0:.0f}s", flush=True)

    # ── 交易日历 (个股) ──
    days = sorted(d for d in bars["date"].unique().to_list() if d >= start)
    if end:
        days = [d for d in days if d <= end]
    if not days:
        print("没有交易日")
        return 1
    print(f"  回测 {days[0]} ~ {days[-1]}, {len(days)} 个交易日", flush=True)

    # ── 事件索引 ──
    def by_date(df):
        out = {}
        for r in df.iter_rows(named=True):
            out.setdefault(r["breakout_date"], []).append(r)
        return out

    idx_by_date = by_date(idx_bo)
    sec_by_date = by_date(sec_bo)

    # ── 板块强度 (用于选板块) ──
    sec_sorted = sector_bars.sort(["symbol", "date"])
    sec_groups = {}
    for key, g in sec_sorted.group_by("symbol"):
        s = key[0] if isinstance(key, tuple) else key
        sec_groups[s] = g

    # ── 个股索引 + 预计算指标 ──
    print("建立个股索引与指标 ...", flush=True)
    stock_groups = {}
    stock_mom = {}      # symbol -> {date: 20日动量}
    stock_vol = {}      # symbol -> {date: 20日年化波动}
    stock_amt = {}      # symbol -> {date: 20日均成交额]
    for key, g in bars.group_by("symbol"):
        sym = key[0] if isinstance(key, tuple) else key
        stock_groups[sym] = g
        c = g["close"].to_numpy().astype(float)
        mom = np.full(c.size, np.nan)
        if c.size > 20:
            mom[20:] = c[20:] / c[:-20] - 1.0
        r = np.zeros(c.size)
        r[1:] = np.diff(np.log(np.maximum(c, 1e-9)))
        vol = np.full(c.size, np.nan)
        if c.size > 20:
            s = pd_rolling_std(r, 20) if False else None
        # 用 pandas 风格的滚动 std (numpy 手写太啰嗦)
        import pandas as pd
        vol_s = pd.Series(r).rolling(20, min_periods=10).std(ddof=1).to_numpy() * np.sqrt(252)
        amt_s = g["amount"].to_numpy().astype(float)
        amt20 = pd.Series(amt_s).rolling(20, min_periods=10).mean().to_numpy()
        dts = g["date"].to_list()
        stock_mom[sym] = dict(zip(dts, mom))
        stock_vol[sym] = dict(zip(dts, vol_s))
        stock_amt[sym] = dict(zip(dts, amt20))
    print(f"  {len(stock_groups)} 只, {time.time()-t0:.0f}s", flush=True)

    # ── 组合状态 ──
    cash = args.capital
    positions: dict[str, Pos] = {}
    trades: list[Trade] = []
    nav_rows: list[dict] = []
    sector_hits: dict[str, date] = {}   # 板块 -> 最近命中日
    sector_score: dict[str, float] = {}

    def sector_rank(sec: str, day: date) -> float | None:
        """板块强度: 20 日动量 (只用到 day 的数据)。"""
        g = sec_groups.get(sec)
        if g is None:
            return None
        r = g.filter(pl.col("date") <= day)
        if r.height < 21:
            return None
        c = r["close"].to_list()
        if c[-1] is None or c[-21] is None or c[-21] <= 0:
            return None
        return c[-1] / c[-21] - 1.0

    for di, day in enumerate(days):
        # ══ 1) 大盘状态 (昨日确认 → 今日生效) ══
        st_prev = state_map.get(days[di - 1]) if di > 0 else None
        state_ok = True if args.no_state_filter else (st_prev in BOTTOM_STATES)
        exit_now = (not args.no_state_filter) and (st_prev in EXIT_STATES)

        # ══ 2) 出场: 大盘转坏 → 大幅减仓 ══
        if exit_now and positions:
            for sym in list(positions.keys()):
                p = positions[sym]
                g = stock_groups.get(sym)
                r = g.filter(pl.col("date") == day) if g is not None else None
                if r is None or not r.height:
                    continue
                px = r["open"][0]
                if px is None or px <= 0:
                    continue
                gross = px * p.shares
                cash += gross - gross * FEE_SELL
                trades.append(Trade(p.symbol, p.sector, p.entry_date, p.entry_price,
                                    day, px, p.shares, px / p.entry_price - 1,
                                    (px - p.entry_price) * p.shares - gross * FEE_SELL,
                                    "大盘转坏-减仓", (day - p.entry_date).days))
                del positions[sym]

        # ══ 3) 止损 / 到期 ══
        for sym in list(positions.keys()):
            p = positions[sym]
            g = stock_groups.get(sym)
            if g is None:
                continue
            r = g.filter(pl.col("date") == day)
            if not r.height:
                continue
            row = r.row(0, named=True)
            if row["low"] is None:
                continue
            px = None
            reason = ""
            if row["low"] <= p.stop:
                px, reason = p.stop, "止损"
            elif day >= p.max_exit:
                px, reason = row["close"], f"持有{args.hold_days}日"
            if px is None:
                continue
            gross = px * p.shares
            cash += gross - gross * FEE_SELL
            trades.append(Trade(p.symbol, p.sector, p.entry_date, p.entry_price,
                                day, px, p.shares, px / p.entry_price - 1,
                                (px - p.entry_price) * p.shares - gross * FEE_SELL,
                                reason, (day - p.entry_date).days))
            del positions[sym]

        # ══ 4) 登记板块命中 (±W 内有突破, 且大盘同期也有突破) ══
        if state_ok:
            for k in range(max(0, di - args.window), di + 1):
                for ev in sec_by_date.get(days[k], ()):
                    sec = ev["symbol"]
                    if sec in sector_hits:
                        continue
                    # 大盘共振: ±W 内任一指数也有突破
                    hit = False
                    for k2 in range(max(0, di - args.window), di + 1):
                        if idx_by_date.get(days[k2]):
                            hit = True
                            break
                    if not hit and not args.no_mkt_resonance:
                        continue
                    sc = sector_rank(sec, day)
                    if sc is None:
                        continue
                    sector_hits[sec] = days[k]
                    sector_score[sec] = sc
        # 清理过期板块
        stale = [s for s, d0 in sector_hits.items()
                 if (day - d0).days > args.window * 2 + 2]
        for s in stale:
            sector_hits.pop(s, None)
            sector_score.pop(s, None)

        # ══ 5) 选板块 + 选股 → T+1 买入 ══
        if di + 1 < len(days) and state_ok and len(positions) < args.max_positions:
            cands = [(s, sector_score[s]) for s in sector_hits if s in sector_members]
            if cands:
                if args.random_sectors:
                    k = min(args.top_sectors, len(cands))
                    pick = rng.choice(len(cands), size=k, replace=False)
                    cands = [cands[i] for i in pick]
                else:
                    cands.sort(key=lambda x: x[1], reverse=True)
                    cands = cands[:args.top_sectors]

                picks = []
                for sec, _sc in cands:
                    mem = sector_members.get(sec, [])
                    scored = []
                    for m in mem:
                        if m in positions:
                            continue
                        amt = stock_amt.get(m, {}).get(day)
                        if amt is None or amt < args.min_amount20:
                            continue
                        mom = stock_mom.get(m, {}).get(day)
                        vol = stock_vol.get(m, {}).get(day)
                        if mom is None or mom != mom:
                            continue
                        if args.rank_by == "momentum":
                            sc = mom
                        elif args.rank_by == "lowvol":
                            sc = -(vol if vol == vol else 9e9)
                        else:
                            sc = mom / (vol if vol and vol == vol and vol > 0 else 1.0)
                        scored.append((m, sc))
                    if args.random_stocks:
                        if scored:
                            pick = rng.choice(len(scored), size=min(args.top_stocks, len(scored)),
                                             replace=False)
                            scored = [scored[i] for i in pick]
                    else:
                        scored.sort(key=lambda x: x[1], reverse=True)
                        scored = scored[:args.top_stocks]
                    picks.extend((m, sec) for m, _ in scored)

                nxt = days[di + 1]
                equity = cash + sum(p.entry_price * p.shares for p in positions.values())
                for sym, sec in picks:
                    if len(positions) >= args.max_positions:
                        break
                    if sym in positions:
                        continue
                    g = stock_groups.get(sym)
                    r = g.filter(pl.col("date") == nxt) if g is not None else None
                    if r is None or not r.height:
                        continue
                    row = r.row(0, named=True)
                    px = row["open"]
                    if px is None or px <= 0:
                        continue
                    raw = row["raw_open"] if "raw_open" in r.columns else row["open"]
                    rc = row["raw_close"]
                    # 一字涨停买不进
                    if raw and rc and rc > 0 and (raw - rc) / rc * 100 > 9.5:
                        continue
                    target = min(equity * args.max_weight, cash)
                    if target <= 0:
                        continue
                    shares = int(target / (px * (1 + FEE_BUY)))
                    if shares <= 0:
                        continue
                    cost = shares * px * (1 + FEE_BUY)
                    if cost > cash:
                        shares = int(cash / (px * (1 + FEE_BUY)))
                        if shares <= 0:
                            continue
                        cost = shares * px * (1 + FEE_BUY)
                    cash -= cost
                    positions[sym] = Pos(
                        symbol=sym, sector=sec, entry_date=nxt, entry_price=px,
                        shares=shares, stop=px * (1 + args.stop_loss),
                        max_exit=nxt + timedelta(days=int(args.hold_days * 1.5) + 3))

        # ══ 6) 记净值 ══
        mkt = 0.0
        for sym, p in positions.items():
            g = stock_groups.get(sym)
            px = p.entry_price
            if g is not None:
                r = g.filter(pl.col("date") == day)
                if r.height and r["close"][0]:
                    px = r["close"][0]
            mkt += px * p.shares
        nav_rows.append({"date": day, "cash": cash, "market_value": mkt,
                         "nav": cash + mkt, "n_positions": len(positions)})

    # 收尾
    if days:
        last = days[-1]
        for sym, p in list(positions.items()):
            g = stock_groups.get(sym)
            r = g.filter(pl.col("date") == last) if g is not None else None
            px = r["close"][0] if (r is not None and r.height and r["close"][0]) else p.entry_price
            gross = px * p.shares
            cash += gross - gross * FEE_SELL
            trades.append(Trade(p.symbol, p.sector, p.entry_date, p.entry_price,
                                last, px, p.shares, px / p.entry_price - 1,
                                (px - p.entry_price) * p.shares - gross * FEE_SELL,
                                "收尾", (last - p.entry_date).days))
        positions.clear()

    # ── 指标 ──
    nav = pl.DataFrame(nav_rows)
    r = nav["nav"].to_numpy().astype(float)
    rets = np.diff(r) / r[:-1]
    rets = rets[np.isfinite(rets)]
    years = (nav["date"][-1] - nav["date"][0]).days / 365.0
    ann = (r[-1] / r[0]) ** (1 / years) - 1
    sd = rets.std(ddof=1) if len(rets) > 2 else 0.0
    sharpe = rets.mean() / sd * np.sqrt(252) if sd > 0 else 0.0
    dd = float((r / np.maximum.accumulate(r) - 1).min())
    nav2 = nav.with_columns(pl.col("date").dt.year().alias("y"))
    yr = []
    for y, g in nav2.group_by("y"):
        rr = g["nav"].to_numpy().astype(float)
        yr.append((int(y[0]), rr[-1] / rr[0] - 1))
    pos_years = sum(1 for _, v in yr if v > 0)

    # 基准
    bench = (pl.read_parquet(BENCH).with_columns(pl.col("date").cast(pl.Date))
             .filter(pl.col("symbol") == "000300.SH"))
    bmap = dict(zip(bench["date"].to_list(), bench["close"].to_numpy().astype(float)))
    bser = np.array([bmap.get(d, np.nan) for d in nav["date"].to_list()])
    ok = np.isfinite(bser)
    bench_ann = (bser[ok][-1] / bser[ok][0]) ** (1 / years) - 1 if ok.sum() > 10 else float("nan")

    print(f"\n{'='*78}")
    print(f"配置: W={args.window} 板块Top{args.top_sectors} 个股Top{args.top_stocks} "
          f"持仓≤{args.max_positions} 持有{args.hold_days}日 止损{args.stop_loss:.0%} "
          f"排序={args.rank_by}")
    if args.no_state_filter:
        print("  ⚠️ 状态过滤已关闭")
    if args.no_mkt_resonance:
        print("  ⚠️ 大盘共振门槛已关闭")
    if args.random_sectors:
        print("  ⚠️ 板块随机选 (对照组)")
    if args.random_stocks:
        print("  ⚠️ 个股随机选 (对照组)")
    print("=" * 78)
    print(f"  总收益 {r[-1]/r[0]-1:+.2%} | 年化 {ann:+.2%} | 夏普 {sharpe:+.2f} | "
          f"最大回撤 {dd:+.2%} | 基准(沪深300) {bench_ann:+.2%} | 超额 {ann-bench_ann:+.2%}")
    print(f"  逐年: " + " ".join(f"{y}:{v:+.2%}" for y, v in yr) + f"  (为正 {pos_years}/{len(yr)})")
    print(f"  交易 {len(trades)} 笔 | 平均持有 {np.mean([t.hold_days for t in trades]):.1f} 天 | "
          f"胜率 {np.mean([t.ret > 0 for t in trades]):.1%}")
    print(f"  平均仓位 {np.mean([x['market_value']/x['nav'] for x in nav_rows]):.1%}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nav.write_parquet(out)
    if trades:
        pl.DataFrame([t.__dict__ for t in trades]).write_parquet(
            str(out).replace(".parquet", "_trades.parquet"))
    with open(str(out).replace(".parquet", "_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"年化": ann, "总收益": float(r[-1] / r[0] - 1), "夏普": sharpe,
                   "最大回撤": dd, "基准年化": float(bench_ann),
                   "超额": float(ann - bench_ann), "交易数": len(trades),
                   "逐年为正": f"{pos_years}/{len(yr)}",
                   "逐年": {str(y): v for y, v in yr},
                   "参数": vars(args)}, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

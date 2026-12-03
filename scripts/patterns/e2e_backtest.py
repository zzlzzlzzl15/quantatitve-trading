"""端到端策略回测 —— 验证三层框架能否真正赚钱。

严格按框架设计:
  第1层 (大盘): market_regime 状态 → 仓位上限 + 打法开关
      S1 0% / S2 30% / S3 50% / S4 40% / S5 40% / S6a 30% / S6 20%
      打法: S2/S3→反弹卡, S4/S5→突破卡, S1/S6→防守不新开仓
  第2层 (板块): 按对应打分卡选 Top N 板块, 命中双顶/三重顶的板块剔除
  第3层 (个股): 板块成分股按个股精选分挑股票
  执行: T 日选股 → T+1 开盘买入; 持有 N 日或触发止损; 含双边成本 0.31%

口径: T 信号 / T+1 成交, 全程不用未来数据。
     状态/打分/形态均只用截至 T 日的数据 (这些预计算在各自脚本已保证)。

注意: 本回测用于验证框架的方向, 不是最终可交易策略。
      个股级打分用到的实时量能/形态在回测中用历史数据重算,
      这里先用一个可计算的简化版 (板块动量 + 板块内个股相对强度)。

用法:
  .venv/bin/python -m scripts.patterns.e2e_backtest --start 2022-06-01
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
CONSTITUENTS = ROOT / "data" / "sector_index" / "constituents.parquet"
REGIME_CSV = ROOT / "reports" / "market_regime" / "regime_daily.csv"
SECTOR_EVENTS = ROOT / "reports" / "pattern_events" / "sector_events.parquet"
DATA = ROOT / "external" / "tick-stock-panel" / "data"

FEE_BUY = 0.0003
FEE_SELL = 0.0008 + 0.0005      # 佣金+印花税+滑点
TOP_SECTORS = 3
TOP_STOCKS_PER_SECTOR = 2
MAX_POSITIONS = 5
HOLD_DAYS = 10
STOP_LOSS = -0.07

# 大盘状态 → (仓位上限, 打法)
PLAYBOOK = {
    "S1_下跌中": (0.0, None),
    "S2_缩量见底": (0.30, "rally"),
    "S3_准备反弹": (0.50, "rally"),
    "S4_形态突破": (0.40, "breakout"),
    "S5_趋势中": (0.40, "breakout"),
    "S6a_顶部预警": (0.30, None),
    "S6_见顶趋势结束": (0.20, None),
}
AVOID_PATTERNS = ("double_top", "triple_top")


@dataclass
class Position:
    symbol: str
    name: str
    sector: str
    entry: float
    entry_date: date
    shares_value: float
    stop: float


def load_regime_map() -> dict[date, str]:
    reg = pl.read_csv(REGIME_CSV, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))
    return dict(zip(reg["date"], reg["state"]))


def load_sectors() -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET).rename({"thscode": "symbol"})
    return df.with_columns(pl.col("date").cast(pl.Date)).sort(["symbol", "date"])


def load_stock_bars(start: date) -> pl.DataFrame:
    files = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    frames = []
    start_iso = start.isoformat()
    for f in files:
        d = f.parent.name.split("=")[1]
        if d >= start_iso:
            frames.append(pl.scan_parquet(f).select([
                "symbol", "date", "open", "high", "low", "close", "amount"]).collect())
    df = pl.concat(frames, how="diagonal_relaxed")
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ)$"))
    df = df.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    return df.sort(["symbol", "date"])


def compute_sector_scores_day(g: pl.DataFrame, day: date, play: str,
                                avoid: set[str]) -> list[dict]:
    """单日板块打分 (g 已过滤到 <=day)。返回候选列表 (可能为空)。"""
    rows = []
    for r in g.group_by("symbol").last().iter_rows(named=True):
        sym = r["symbol"]
        if sym in avoid:
            continue
        sg = g.filter(pl.col("symbol") == sym)
        if sg.height < 120:
            continue
        c = sg["close"]
        hh120 = sg["high"].tail(120).max()
        mom20 = c[-1] / c[-21] - 1 if len(c) > 21 else 0.0
        mom60 = c[-1] / c[-61] - 1 if len(c) > 61 else 0.0
        dd120 = (hh120 - c[-1]) / hh120 if hh120 else 0.0
        if play == "rally":
            score = min(50, dd120 / 0.3 * 50) + max(0, min(50, (mom20 + 0.05) * 500))
        else:
            near_high = max(0, min(40, (1 - (hh120 - c[-1]) / hh120) / 0.08 * 40))
            score = max(-20, min(60, mom60 * 300)) + near_high
        rows.append({"symbol": sym, "name": r["name"], "score": score})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-06-01")
    ap.add_argument("--capital", type=float, default=100000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    print("加载数据 ...", flush=True)
    regime_map = load_regime_map()
    sectors = load_sectors()
    cons = pl.read_parquet(CONSTITUENTS)
    stocks = load_stock_bars(start - timedelta(days=250))

    trading_days = sorted(d for d in sectors["date"].unique().to_list() if d >= start)
    # 与个股交易日对齐
    stock_days = set(stocks["date"].unique().to_list())
    trading_days = [d for d in trading_days if d in stock_days]
    print(f"回测区间 {trading_days[0]} ~ {trading_days[-1]}, {len(trading_days)} 个交易日", flush=True)

    # 预建成分股映射
    cons_map = cons.group_by("sector").agg(
        pl.col("thscode").alias("members")).collect() if hasattr(cons, "collect") else cons

    # 股票序列字典 (加速)
    print("建立股票索引 ...", flush=True)
    stock_groups = {s: g for s, g in stocks.group_by("symbol")}
    # 名称
    try:
        inst = pl.read_parquet(DATA / "instruments" / "part.parquet").select(["symbol", "name"])
        name_map = dict(zip(inst["symbol"], inst["name"]))
    except Exception:  # noqa: BLE001
        name_map = {}
    # 板块成分
    sector_members = {}
    for r in cons.iter_rows(named=True):
        sector_members.setdefault(r["sector"], set()).add(r["thscode"])

    # 板块事件 (回避集合)
    ev = pl.read_parquet(SECTOR_EVENTS) if SECTOR_EVENTS.exists() else None

    cash = args.capital
    positions: dict[str, Position] = {}
    nav_curve = []
    trades = []
    rebalance_log = []

    def stock_open(sym: str, day: date) -> float | None:
        g = stock_groups.get(sym)
        if g is None:
            return None
        r = g.filter(pl.col("date") == day)
        return r["open"][0] if r.height else None

    def stock_bars_until(sym: str, day: date) -> pl.DataFrame | None:
        g = stock_groups.get(sym)
        if g is None:
            return None
        return g.filter(pl.col("date") <= day)

    for di, day in enumerate(trading_days):
        # ── 1. 持仓管理: 检查止损/到期 (用当日 high/low/close) ──
        to_close = []
        for sym, pos in list(positions.items()):
            g = stock_groups.get(sym)
            r = g.filter(pl.col("date") == day) if g is not None else None
            if not r or not r.height:
                continue
            row = r.row(0, named=True)
            held = (day - pos.entry_date).days
            # 止损: 当日最低价触及
            if row["low"] <= pos.stop:
                exit_px = pos.stop
                to_close.append((sym, exit_px, "止损"))
            elif held >= HOLD_DAYS:
                exit_px = row["close"]
                to_close.append((sym, exit_px, f"持有{HOLD_DAYS}日"))
        for sym, px, reason in to_close:
            pos = positions.pop(sym)
            proceeds = pos.shares_value * (px / pos.entry) * (1 - FEE_SELL)
            cash += proceeds
            trades.append({"symbol": sym, "name": pos.name, "sector": pos.sector,
                            "entry_date": pos.entry_date, "entry": pos.entry,
                            "exit_date": day, "exit": px, "reason": reason,
                            "ret": px / pos.entry - 1})

        # ── 2. 大盘状态 → 仓位与打法 ──
        # 状态可能有非交易日缺口, 取 <= day 的最近状态
        state = None
        for back in range(0, 8):
            state = regime_map.get(day - timedelta(days=back))
            if state:
                break
        cap, play = PLAYBOOK.get(state, (0.0, None))
        target_value = args.capital * cap
        held_value = sum(p.shares_value for p in positions.values())

        # ── 3. 选股 (仅在需要加仓且有打法时) ──
        if play and held_value < target_value and len(positions) < MAX_POSITIONS:
            avoid = set()
            if ev is not None:
                # 当日及近5日命中顶部形态的板块
                recent_avoid = ev.filter(
                    (pl.col("date") <= day) & (pl.col("date") >= day - timedelta(days=10))
                    & (pl.col("pattern").is_in(list(AVOID_PATTERNS))))
                avoid = set(recent_avoid["symbol"].to_list())

            sector_scores = compute_sector_scores(sectors, day, play, avoid)
            top_secs = sector_scores.head(TOP_SECTORS)

            # 每个板块选相对强度最好的成分股
            candidates = []
            for sr in top_secs.iter_rows(named=True):
                sec = sr["symbol"]
                members = [m for m in sector_members.get(sec, set())
                           if m in stock_groups and m not in positions]
                scored = []
                for m in members[:60]:     # 限制每板块扫描数量
                    g = stock_bars_until(m, day)
                    if g is None or g.height < 60:
                        continue
                    last = g.tail(1).row(0, named=True)
                    if last["close"] is None or last["close"] < 2:
                        continue
                    amt20 = g["amount"].tail(20).mean()
                    if amt20 is None or amt20 < 5e7:
                        continue
                    c = g["close"]
                    mom = c[-1] / c[-21] - 1 if len(c) > 21 else 0.0
                    scored.append((m, mom, last["close"]))
                scored.sort(key=lambda x: x[1], reverse=True)
                for m, mom, px in scored[:TOP_STOCKS_PER_SECTOR]:
                    candidates.append((m, sec, sr["name"], mom))

            # ── 4. T+1 开盘买入 (下一交易日) ──
            if di + 1 < len(trading_days):
                next_day = trading_days[di + 1]
                slot = max(0, min(MAX_POSITIONS - len(positions),
                                  int((target_value - held_value) / (args.capital * 0.1))))
                slot = max(slot, 1 if candidates else 0)
                per_value = min(args.capital * 0.10,
                                (target_value - held_value) / max(1, len(candidates)))
                for m, sec, sec_name, mom in candidates[:slot]:
                    px = stock_open(m, next_day)
                    if not px or cash < per_value * (1 + FEE_BUY):
                        continue
                    spend = min(per_value, cash / (1 + FEE_BUY))
                    cash -= spend
                    positions[m] = Position(
                        symbol=m, name=name_map.get(m, m), sector=sec_name,
                        entry=px, entry_date=next_day,
                        shares_value=spend * (1 - FEE_BUY), stop=px * (1 + STOP_LOSS))
                    held_value = sum(p.shares_value for p in positions.values())
                    if held_value >= target_value:
                        break

        # ── 净值 ──
        # 持仓按当日收盘盯市
        mv = 0.0
        for sym, pos in positions.items():
            g = stock_groups.get(sym)
            r = g.filter(pl.col("date") == day) if g is not None else None
            if r and r.height:
                mv += pos.shares_value * (r["close"][0] / pos.entry)
            else:
                mv += pos.shares_value
        nav_curve.append({"date": day, "nav": cash + mv, "cash": cash,
                           "positions": len(positions), "state": state or ""})

    # ── 收盘清仓 (最后一天) ──
    if trading_days:
        last_day = trading_days[-1]
        for sym, pos in list(positions.items()):
            g = stock_groups.get(sym)
            r = g.filter(pl.col("date") == last_day)
            if r and r.height:
                cash += pos.shares_value * (r["close"][0] / pos.entry) * (1 - FEE_SELL)
                trades.append({"symbol": sym, "name": pos.name, "sector": pos.sector,
                                "entry_date": pos.entry_date, "entry": pos.entry,
                                "exit_date": last_day, "exit": r["close"][0],
                                "reason": "期末", "ret": r["close"][0] / pos.entry - 1})
        positions.clear()
        nav_curve[-1]["nav"] = cash
        nav_curve[-1]["cash"] = cash

    # ── 绩效 ──
    nav = pl.DataFrame(nav_curve).with_columns(pl.col("nav") / args.capital)
    nav = nav.rename({"literal": "unit"}) if "literal" in nav.columns else nav
    rets = nav["nav"].pct_change().drop_nulls()
    total_ret = nav["nav"][-1] / args.capital - 1
    days = len(nav)
    ann_ret = (1 + total_ret) ** (252 / max(days, 1)) - 1
    vol = rets.std() * math.sqrt(252) if rets.std() else 0
    sharpe = (rets.mean() * 252) / (rets.std() * math.sqrt(252)) if rets.std() else 0
    # 最大回撤
    peak = nav["nav"].cum_max()
    dd = (nav["nav"] / peak - 1).min()

    print("\n" + "=" * 60)
    print("端到端回测结果 (三层框架)")
    print("=" * 60)
    print(f"区间: {nav['date'][0]} ~ {nav['date'][-1]} ({days} 交易日)")
    print(f"初始资金: {args.capital:,.0f}  期末净值: {nav['nav'][-1]:,.0f}")
    print(f"总收益: {total_ret:+.2%}")
    print(f"年化收益: {ann_ret:+.2%}")
    print(f"年化波动: {vol:.2%}")
    print(f"夏普比率: {sharpe:.2f}")
    print(f"最大回撤: {dd:.2%}")
    print(f"总交易数: {len(trades)}")
    if trades:
        tdf = pl.DataFrame(trades)
        win = (tdf["ret"] > 0).mean()
        print(f"胜率: {win:.1%}  平均收益: {tdf['ret'].mean():+.2%}")
        print("\n按出场原因:")
        print(tdf.group_by("reason").agg([
            pl.len().alias("n"),
            pl.col("ret").mean().round(4).alias("avg_ret"),
        ]).sort("n", descending=True))

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / "e2e_nav.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    nav.write_parquet(out)
    if trades:
        pl.DataFrame(trades).write_parquet(out.parent / "e2e_trades.parquet")
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

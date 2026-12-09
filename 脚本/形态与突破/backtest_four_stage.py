"""四段式形态突破策略 —— 回测引擎。

## 用户定义的策略 (2026-12-08)

> 大盘形态突破 → 挑选板块的形态突破 → 个股的形态突破买入 →
> 大盘的趋势结束进行大幅减仓, 个股趋势结束直接了结

把它翻译成一个**状态机**:

| 阶段 | 触发 | 动作 |
|---|---|---|
| ① 大盘形态突破 | 三大指数任一出现**底部**形态突破 (几何检测器) | 进入"可开仓"状态 |
| ② 选板块形态突破 | ① 成立后的 W 天内, 板块出现**底部**形态突破 | 板块进入候选池, 按形态质量/强度排序取 Top N |
| ③ 个股形态突破买入 | ② 成立后的 W 天内, 板块成分股出现**底部**形态突破 | T+1 买入 |
| ④ 大盘趋势结束 | regime 进入 S6a/S6, 或指数出现**顶部**形态 | 大幅减仓 (目标仓位 → 减仓档) |
| ⑤ 个股趋势结束 | 个股出现**顶部**形态突破 | 直接了结该持仓 |

## 时点纪律 (全部无未来数据)

- 大盘突破日 T → 板块候选在 T+1 起生效
- 板块突破日 T → 个股候选在 T+1 起生效
- 个股突破日 T → **T+1 开盘买入**
- 大盘趋势结束确认日 T → **T+1 减仓**
- 个股顶部形态确认日 T → **T+1 卖出**

## 成本

    买入 0.03% + 0.05% 滑点 = 0.08%
    卖出 0.08% (佣金+印花税) + 0.05% 滑点 = 0.13%
    单边往返 0.21%

## 对照组 (用来回答"每一段到底贡献多少")

| 组 | 说明 |
|---|---|
| `full` | 完整四段式 |
| `no-index` | 去掉①大盘突破门槛 (板块+个股形态直接买) |
| `no-sector` | 去掉②板块形态筛选 (任意板块的个股形态突破都买) |
| `no-stock` | 去掉③个股形态筛选 (板块突破时买板块内最强的股) |
| `no-exit` | 去掉④⑤减仓/了结 (只有止损与到期) |
| `random` | 同样的信号日、同样的持仓数, **随机选股** |
| `buy-hold` | 全池等权买入持有 |

## 用法

    .venv/bin/python 脚本/形态与突破/backtest_four_stage.py --start 2022-10-01
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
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
CONS = ROOT / "external" / "tick-stock-panel" / "data" / "sector_constituents" / "part.parquet"
IDX_BO = ROOT / "reports" / "pattern_events" / "index_breakouts_v2.parquet"
SEC_BO = ROOT / "reports" / "pattern_events" / "sector_breakouts_v2.parquet"
STK_BO = ROOT / "reports" / "pattern_events" / "stock_breakouts.parquet"
REGIME = ROOT / "reports" / "market_regime" / "regime_daily.csv"

FEE_BUY = 0.0003 + 0.0005
FEE_SELL = 0.0008 + 0.0005

# 大盘"趋势结束"状态 (用于减仓)
TREND_END_STATES = ("S6a_顶部预警", "S6_见顶趋势结束")
# 个股"趋势结束"形态 (顶部形态 → 了结)
TOP_PATTERNS = ("double_top", "triple_top", "inverse_head_shoulders")
# 板块"趋势结束"形态 (可选的板块级回避)
SECTOR_TOP_PATTERNS = ("double_top", "triple_top")


@dataclass
class Position:
    symbol: str
    sector: str
    entry_date: date
    entry_price: float
    shares: int
    stop: float
    pattern: str
    scale: str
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
    entry_pattern: str


# ─────────────────────────── 数据加载 ───────────────────────────

def load_regime() -> dict[date, str]:
    df = pl.read_csv(REGIME, try_parse_dates=True)
    if df.schema.get("date") != pl.Date:
        df = df.with_columns(pl.col("date").cast(pl.Date))
    return dict(zip(df["date"].to_list(), df["state"].to_list()))


def load_index_breakouts() -> pl.DataFrame:
    """指数形态突破 (底部=开仓触发, 顶部=趋势结束)。"""
    df = pl.read_parquet(IDX_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    return df


def load_sector_breakouts() -> pl.DataFrame:
    df = pl.read_parquet(SEC_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    return df.filter(pl.col("direction") == "bottom")


def load_stock_breakouts() -> pl.DataFrame:
    df = pl.read_parquet(STK_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    return df


def load_stock_bars(start: date) -> pl.DataFrame:
    import glob
    frames = []
    for path in sorted(glob.glob(str(DATA / "kline_daily_enriched" / "date=*" / "part.parquet"))):
        d = path.split("date=")[1].split("/")[0]
        if d < start.isoformat():
            continue
        frames.append(pl.scan_parquet(path).select([
            "symbol", "date", "open", "high", "low", "close",
            "volume", "amount"]).collect())
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed")
    df = df.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    return df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$")).sort(
        ["symbol", "date"])


# ─────────────────────────── 主回测 ───────────────────────────

def _momentum_map(bars: pl.DataFrame, days: list[date]) -> dict[str, dict[date, float]]:
    """预先算好 每只股票 × 每个交易日 的 20 日动量 (一次向量化)。

    只用于 `no-stock` 消融组 —— 那里每天都要对每个板块的成分股排序,
    逐日 filter 的写法是 O(板块×成分股×天数), 跑不出来。
    """
    df = (bars.sort(["symbol", "date"])
          .with_columns(
              (pl.col("close") / pl.col("close").shift(20) - 1.0)
              .over("symbol").alias("mom20"))
          .filter(pl.col("mom20").is_not_null()))
    out: dict[str, dict[date, float]] = {}
    for sym, g in df.group_by("symbol"):
        s = sym[0] if isinstance(sym, tuple) else sym
        out[s] = dict(zip(g["date"].to_list(), g["mom20"].to_list()))
    return out


def run_backtest(
    bars: pl.DataFrame,
    sector_bars: pl.DataFrame,
    idx_bo: pl.DataFrame,
    sec_bo: pl.DataFrame,
    stk_bo: pl.DataFrame,
    regime: dict[date, str],
    members: dict[str, set[str]],
    ticker2sector: dict[str, list[str]],
    *,
    start: date,
    end: date | None,
    capital: float = 100_000.0,
    index_window: int = 0,
    sector_window: int = 10,
    stock_window: int = 10,
    top_sectors: int = 3,
    top_stocks_per_sector: int = 2,
    max_positions: int = 6,
    hold_days: int = 20,
    stop_loss: float = -0.07,
    use_index: bool = True,
    use_sector: bool = True,
    use_stock: bool = True,
    use_exits: bool = True,
    use_index_exit: bool = True,   # ④ 大盘趋势结束 → 减仓
    use_stock_exit: bool = True,   # ⑤ 个股趋势结束 → 了结
    # ⑤ 只用**已验证**的个股回避信号 (double_top @ major/grand),
    #    还是所有顶部形态 (含未验证的 triple_top @ 各级别)。
    #    见 脚本/形态与突破/stock_signal_scorecard.py 的 STOCK_AVOID_SIGNALS。
    stock_exit_verified_only: bool = False,
    random_pick: bool = False,
    seed: int = 20240101,
    min_amount20: float = 5e7,
) -> tuple[list[Trade], list[dict]]:
    import random
    rng = random.Random(seed)

    # ── 交易日历 (以个股日K为准, 保证能成交) ──
    days = sorted(d for d in bars["date"].unique().to_list() if d >= start)
    if end:
        days = [d for d in days if d <= end]
    if not days:
        return [], []
    day_index = {d: i for i, d in enumerate(days)}

    # ── 事件索引 (按日期排好, 用 bisect 找窗口) ──
    def index_events(df: pl.DataFrame, date_col: str = "breakout_date") -> dict:
        out: dict[object, list[dict]] = {}
        if df.is_empty():
            return out
        for r in df.iter_rows(named=True):
            out.setdefault(r[date_col], []).append(r)
        return out

    idx_bot = idx_bo.filter(pl.col("direction") == "bottom")
    idx_top = idx_bo.filter(pl.col("direction") == "top")
    idx_bot_by_date = index_events(idx_bot)
    idx_top_by_date = index_events(idx_top)
    sec_by_date = index_events(sec_bo)
    stk_bot_by_date = index_events(stk_bo.filter(pl.col("direction") == "bottom"))
    stk_top_by_date = index_events(stk_bo.filter(pl.col("direction") == "top"))

    def window_events(by_date: dict, i: int, w: int, upto: int | None = None) -> list[dict]:
        """取交易日 i 前后 w 个**交易日**内的事件。

        ⚠️ `upto` 是**硬性上界** —— 只允许看到第 `upto` 个交易日 (含) 及更早的事件。
        没有这个上界时, 窗口会包含**未来**的事件 (i+w > i), 那就是未来函数:
        实测个股突破在信号日之前就买入了 (入场日早于信号日 5 天)。

        调用约定:
            - 候选池登记 (板块/个股): 用 upto = di - 1 (只看昨日及更早)
            - 开仓决策 (在 di 日做, di+1 成交): 也用 upto = di - 1
        """
        hi = i + w + 1
        if upto is not None:
            hi = min(hi, upto + 1)
        lo = max(0, i - w)
        if hi <= lo:
            return []
        out = []
        for k in range(lo, hi):
            out.extend(by_date.get(days[k], ()))
        return out

    # ── 个股行情索引 ──
    stock_groups: dict[str, pl.DataFrame] = {}
    for key, g in bars.group_by("symbol"):
        sym = key[0] if isinstance(key, tuple) else key
        stock_groups[sym] = g

    def bar_of(sym: str, d: date):
        g = stock_groups.get(sym)
        if g is None:
            return None
        r = g.filter(pl.col("date") == d)
        return r.row(0, named=True) if r.height else None

    # ── 板块强度 (用于板块排序) ──
    sec_sorted = sector_bars.sort(["symbol", "date"])
    sec_groups: dict[str, pl.DataFrame] = {}
    for key, g in sec_sorted.group_by("symbol"):
        sym = key[0] if isinstance(key, tuple) else key
        sec_groups[sym] = g

    def sector_momentum(sec: str, d: date) -> float:
        """板块 20 日动量 (只用截至 d 的数据)。"""
        g = sec_groups.get(sec)
        if g is None:
            return -9e9
        r = g.filter(pl.col("date") <= d)
        if r.height < 21:
            return -9e9
        c = r["close"].to_list()
        return c[-1] / c[-21] - 1.0

    # ── 组合状态 ──
    cash = capital
    positions: dict[str, Position] = {}
    trades: list[Trade] = []
    nav_rows: list[dict] = []
    # 板块候选池: 板块 → (首次突破日, 形态质量)
    sector_pool: dict[str, tuple[date, float]] = {}
    # 个股候选池: 个股 → (首次突破日, 所属板块, 形态, 级别)
    stock_pool: dict[str, tuple[date, str, str, str]] = {}
    # 20 日动量表 (只在 no-stock 消融组需要, 懒建一次)
    mom_map: dict[str, dict[date, float]] | None = None

    for di, day in enumerate(days):
        # ══ ① 大盘趋势结束 → 大幅减仓 ══
        if use_exits and use_index_exit:
            state = regime.get(day)
            # 用**昨日**的状态 (T-1 收盘确认 → T 日生效), 与入场口径一致
            state_prev = regime.get(days[di - 1]) if di > 0 else None
            trend_end = (state_prev in TREND_END_STATES)
            # 指数顶部形态 (昨日确认)
            idx_top_hit = False
            if di > 0:
                idx_top_hit = bool(window_events(idx_top_by_date, di - 1, 0, upto=di - 1))
            if trend_end or idx_top_hit:
                # 大幅减仓: 目标仓位降到 30%
                target_ratio = 0.30
                held = sum(p.entry_price * p.shares for p in positions.values())
                nav_now = cash + held
                want = nav_now * target_ratio
                if held > want:
                    # 按持仓市值从大到小减 (先减最大的)
                    order = sorted(positions.values(),
                                   key=lambda p: p.entry_price * p.shares, reverse=True)
                    for p in order:
                        if held <= want:
                            break
                        b = bar_of(p.symbol, day)
                        if b is None or b["open"] is None or b["open"] <= 0:
                            continue
                        px = b["open"]
                        frac = 1.0 if (held - p.entry_price * p.shares) <= want else 0.5
                        shares = int(p.shares * frac)
                        if shares <= 0:
                            continue
                        gross = px * shares
                        cash += gross - gross * FEE_SELL
                        held -= p.entry_price * shares
                        pos = positions[p.symbol]
                        pnl = (px - p.entry_price) * shares - gross * FEE_SELL
                        trades.append(Trade(
                            symbol=p.symbol, sector=p.sector, entry_date=p.entry_date,
                            entry_price=p.entry_price, exit_date=day, exit_price=px,
                            shares=shares, ret=px / p.entry_price - 1.0,
                            pnl=pnl, reason="大盘趋势结束-减仓",
                            entry_pattern=pos.pattern))
                        if frac >= 1.0:
                            positions.pop(p.symbol, None)
                        else:
                            p.shares -= shares
                            p.stop = p.stop  # 剩余仓位保留止损

        # ══ ② 个股趋势结束 → 直接了结 ══
        if use_exits and use_stock_exit and di > 0:
            top_events = window_events(stk_top_by_date, di - 1, 0, upto=di - 1)
            for ev in top_events:
                if stock_exit_verified_only:
                    # 只认已验证的: double_top @ major/grand
                    if (ev.get("pattern"), ev.get("scale")) not in (
                            ("double_top", "major"), ("double_top", "grand")):
                        continue
                sym = ev["symbol"]
                pos = positions.get(sym)
                if pos is None:
                    continue
                b = bar_of(sym, day)
                if b is None or b["open"] is None or b["open"] <= 0:
                    continue
                px = b["open"]
                gross = px * pos.shares
                cash += gross - gross * FEE_SELL
                trades.append(Trade(
                    symbol=sym, sector=pos.sector, entry_date=pos.entry_date,
                    entry_price=pos.entry_price, exit_date=day, exit_price=px,
                    shares=pos.shares, ret=px / pos.entry_price - 1.0,
                    pnl=(px - pos.entry_price) * pos.shares - gross * FEE_SELL,
                    reason=f"个股顶部形态({ev['pattern']})-了结",
                    entry_pattern=pos.pattern))
                positions.pop(sym, None)

        # ══ 止损 / 到期 ══
        to_close = []
        for sym, pos in positions.items():
            b = bar_of(sym, day)
            if b is None or b["low"] is None:
                continue
            if b["low"] <= pos.stop:
                to_close.append((sym, pos.stop, "止损"))
            elif day >= pos.max_exit:
                to_close.append((sym, b["close"], f"持有{hold_days}日"))
        for sym, px, reason in to_close:
            pos = positions.pop(sym)
            gross = px * pos.shares
            cash += gross - gross * FEE_SELL
            trades.append(Trade(
                symbol=sym, sector=pos.sector, entry_date=pos.entry_date,
                entry_price=pos.entry_price, exit_date=day, exit_price=px,
                shares=pos.shares, ret=px / pos.entry_price - 1.0,
                pnl=(px - pos.entry_price) * pos.shares - gross * FEE_SELL,
                reason=reason, entry_pattern=pos.pattern))

        # ══ ③ 选板块 (② 阶段) ══
        if use_index:
            # ① 大盘形态突破: 用**昨日**确认的大盘突破 (T-1 → T 日可开仓)
            idx_ok = bool(window_events(idx_bot_by_date, di - 1, index_window, upto=di - 1)) if di > 0 else False
        else:
            idx_ok = True

        if use_sector:
            # 板块底部突破 → 进入候选池
            sec_events = window_events(sec_by_date, di, sector_window, upto=di - 1)
            for ev in sec_events:
                sec = ev["symbol"]
                q = float(ev.get("formed_quality") or 0.0)
                cur = sector_pool.get(sec)
                if cur is None or q > cur[1]:
                    sector_pool[sec] = (ev["breakout_date"], q)
            # 清理过期候选 (突破后 sector_window 天失效)
            sector_pool = {s: v for s, v in sector_pool.items()
                           if (day - v[0]).days <= sector_window * 2}
        else:
            # 不用板块形态: 所有板块都是候选
            sec_events = []

        # ══ ④ 个股形态突破 → 买入候选 ══
        if use_stock:
            stk_events = window_events(stk_bot_by_date, di, stock_window, upto=di - 1)
            for ev in stk_events:
                sym = ev["symbol"]
                if sym in stock_pool:
                    continue
                # ⚠️ 成分表的键是 6 位 ticker (000001), 而形态事件的 symbol 是
                #    带后缀的 (000001.SZ) —— 不去后缀就**永远查不到**板块,
                #    个股候选池恒为空 (实测 stock_pool 恒为 0)。
                ticker = sym.split(".")[0]
                secs = ticker2sector.get(ticker, ())
                if not secs:
                    continue
                # 该个股必须属于某个**已突破**的板块 (若用了板块形态)
                if use_sector:
                    hit = [s for s in secs if s in sector_pool]
                    if not hit:
                        continue
                    sec = max(hit, key=lambda s: sector_pool[s][1])
                else:
                    sec = secs[0]
                stock_pool[sym] = (ev["breakout_date"], sec, ev["pattern"],
                                   ev.get("scale") or "")
        else:
            # 消融: 去掉③个股形态门槛 —— 板块一突破就直接买该板块里
            # **相对强度最强**的成分股 (用截至 day 的数据算 20 日动量)。
            #
            # ⚠️ 性能: 不能每天对每个板块的每只成分股做一次 DataFrame.filter
            #    (O(板块数 × 成分股数 × 交易日), 实测跑不出来)。
            #    改成: 预先算好"每只股票每个交易日的 20 日动量" (一次向量化),
            #    再按板块取 Top-N。
            #    ⚠️ 这个 map 必须在**循环外**建一次 —— 放在循环里会重复建
            #    1000+ 次, 跑不出来。
            if mom_map is None:
                mom_map = _momentum_map(bars, days)
            for sec in list(sector_pool.keys()):
                mem = members.get(sec)
                if not mem:
                    continue
                scored = []
                for m in mem:
                    mm = mom_map.get(m)
                    if mm is None:
                        continue
                    v = mm.get(day)
                    if v is None:
                        continue
                    scored.append((m, v))
                scored.sort(key=lambda x: x[1], reverse=True)
                for m, _mom in scored[:top_stocks_per_sector]:
                    if m in stock_pool:
                        continue
                    stock_pool[m] = (sector_pool[sec][0], sec, "sector_only", "")

        # ══ ⑤ 买入 (T+1 开盘) ══
        # ⚠️ ① 大盘形态突破是**开仓门槛**: 没有大盘突破就不开新仓。
        #    (用户定义: "大盘形态突破, 这个时候挑选板块的形态突破")
        if di + 1 < len(days) and len(positions) < max_positions and idx_ok:
            # 按信号新鲜度排序 (新的优先), 同新鲜度按形态质量
            cands = [(sym, v) for sym, v in stock_pool.items()
                     if sym not in positions
                     and (day - v[0]).days <= stock_window * 2]
            if cands:
                cands.sort(key=lambda x: (x[1][0], x[0]), reverse=True)
                # 板块配额: 每个板块最多 top_stocks_per_sector 只, 板块最多 top_sectors 个
                sec_count: dict[str, int] = {}
                sec_used: set[str] = set()
                picked = []
                for sym, v in cands:
                    sec = v[1]
                    if sec not in sector_pool and use_sector:
                        continue
                    if sec not in sec_used:
                        if len(sec_used) >= top_sectors:
                            continue
                        sec_used.add(sec)
                    if sec_count.get(sec, 0) >= top_stocks_per_sector:
                        continue
                    sec_count[sec] = sec_count.get(sec, 0) + 1
                    picked.append((sym, v))
                    if len(picked) >= max_positions:
                        break

                # 随机对照组: 同样数量的候选, 但随机选股
                if random_pick:
                    pool = [c for c in cands]
                    k = min(len(picked), len(pool))
                    picked = [(pool[rng.randrange(len(pool))][0], pool[0][1])
                              for _ in range(k)]
                    picked = [(s, v) for s, v in picked if s not in positions]

                nxt = days[di + 1]
                for sym, v in picked:
                    if len(positions) >= max_positions:
                        break
                    if sym in positions:
                        continue
                    b = bar_of(sym, nxt)
                    if b is None or b["open"] is None or b["open"] <= 0:
                        continue
                    px = b["open"]
                    # 流动性过滤
                    g = stock_groups.get(sym)
                    if g is not None:
                        r = g.filter(pl.col("date") <= day)
                        if r.height >= 20:
                            amt = r["amount"].tail(20).mean()
                            if amt is not None and amt < min_amount20:
                                continue
                        if r.height and (r["close"][-1] is None or r["close"][-1] < 2):
                            continue
                    # 仓位: 等额, 受总仓位上限约束
                    held_val = sum(p.entry_price * p.shares for p in positions.values())
                    nav_now = cash + held_val
                    target = nav_now * 0.15
                    if target > cash:
                        target = cash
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
                    positions[sym] = Position(
                        symbol=sym, sector=v[1], entry_date=nxt, entry_price=px,
                        shares=shares, stop=px * (1 + stop_loss),
                        pattern=v[2], scale=v[3],
                        max_exit=nxt + timedelta(days=int(hold_days * 1.5) + 3))
                    stock_pool.pop(sym, None)

        # ══ 记净值 ══
        mkt = 0.0
        for sym, pos in positions.items():
            b = bar_of(sym, day)
            px = b["close"] if (b and b["close"] and b["close"] > 0) else pos.entry_price
            mkt += px * pos.shares
        nav_rows.append({
            "date": day, "cash": cash, "market_value": mkt,
            "nav": cash + mkt, "n_positions": len(positions),
        })

    # 收尾
    if days:
        last = days[-1]
        for sym, pos in list(positions.items()):
            b = bar_of(sym, last)
            px = b["close"] if (b and b["close"] and b["close"] > 0) else pos.entry_price
            gross = px * pos.shares
            cash += gross - gross * FEE_SELL
            trades.append(Trade(
                symbol=sym, sector=pos.sector, entry_date=pos.entry_date,
                entry_price=pos.entry_price, exit_date=last, exit_price=px,
                shares=pos.shares, ret=px / pos.entry_price - 1.0,
                pnl=(px - pos.entry_price) * pos.shares - gross * FEE_SELL,
                reason="收尾", entry_pattern=pos.pattern))
            positions.pop(sym, None)

    return trades, nav_rows


def stats(nav_rows: list[dict], capital: float, bench: pl.DataFrame | None,
          start: date) -> dict:
    if not nav_rows:
        return {}
    nav = pl.DataFrame(nav_rows)
    r = nav["nav"].to_numpy().astype(float)
    days = (nav["date"][-1] - nav["date"][0]).days
    years = max(days / 365.0, 1 / 365)
    total = r[-1] / r[0] - 1
    ann = (1 + total) ** (1 / years) - 1 if total > -1 else -1.0
    rets = np.diff(r) / r[:-1]
    rets = rets[np.isfinite(rets)]
    sd = rets.std() if len(rets) else 0.0
    sharpe = rets.mean() / sd * math.sqrt(252) if sd > 0 else 0.0
    peak = np.maximum.accumulate(r)
    mdd = float((r / peak - 1).min())
    t = rets.mean() / (sd / math.sqrt(len(rets))) if len(rets) > 2 and sd > 0 else 0.0
    out = {
        "总收益": total, "年化": ann, "最大回撤": mdd, "夏普": sharpe,
        "年化波动": sd * math.sqrt(252), "日收益t": t, "交易日数": len(rets),
    }
    # 基准 (沪深300)
    if bench is not None and not bench.is_empty():
        b = bench.filter(pl.col("date") >= start)
        if b.height > 2:
            br = b["close"].to_numpy().astype(float)
            bmap = dict(zip(b["date"].to_list(), br))
            bser = np.array([bmap.get(d, np.nan) for d in nav["date"].to_list()])
            ok = np.isfinite(bser)
            if ok.sum() > 10:
                bser = bser[ok]
                rser = r[ok]
                b0, b1 = bser[0], bser[-1]
                out["基准"] = "沪深300"
                out["基准同期"] = b1 / b0 - 1
                out["超额"] = (rser[-1] / rser[0]) / (b1 / b0) - 1
                ex = (rser / rser[0]) / (bser / bser[0]) - 1
                d = np.diff(ex)
                d = d[np.isfinite(d)]
                out["超额t"] = (d.mean() / (d.std() / math.sqrt(len(d)))
                                if len(d) > 2 and d.std() > 0 else 0.0)
    # 逐年
    df = nav.with_columns(pl.col("date").dt.year().alias("y"))
    yr = []
    for y, g in df.group_by("y"):
        rr = g["nav"].to_numpy().astype(float)
        yr.append((y[0], rr[-1] / rr[0] - 1, float((rr / np.maximum.accumulate(rr) - 1).min())))
    out["逐年"] = yr
    out["逐年为正"] = f"{sum(1 for _, v, _ in yr if v > 0)}/{len(yr)}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-10-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--capital", type=float, default=100_000.0)
    ap.add_argument("--index-window", type=int, default=0,
                    help="大盘突破后多少个交易日内允许开仓")
    ap.add_argument("--sector-window", type=int, default=10)
    ap.add_argument("--stock-window", type=int, default=10)
    ap.add_argument("--top-sectors", type=int, default=3)
    ap.add_argument("--top-stocks", type=int, default=2)
    ap.add_argument("--max-positions", type=int, default=6)
    ap.add_argument("--hold-days", type=int, default=20)
    ap.add_argument("--stop-loss", type=float, default=-0.07)
    ap.add_argument("--groups", default="full,no-index,no-sector,no-stock,no-exit,random",
                    help="逗号分隔要跑的组")
    ap.add_argument("--seed", type=int, default=20240101)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else None

    print("加载数据 ...", flush=True)
    regime = load_regime()
    idx_bo = load_index_breakouts()
    sec_bo = load_sector_breakouts()
    stk_bo = load_stock_breakouts()
    cons = pl.read_parquet(CONS)
    ticker2sector: dict[str, list[str]] = {}
    sector_members: dict[str, set[str]] = {}
    for r in cons.iter_rows(named=True):
        ticker2sector.setdefault(r["ticker"], []).append(r["sector"])
        # 成分股要带后缀 (000001.SZ) 才能和行情表的 symbol 对上
        suffix = ".SZ" if r["ticker"][0] in "0123" else (
            ".BJ" if r["ticker"][:2] in ("43", "83", "87", "88", "92") else ".SH")
        sector_members.setdefault(r["sector"], set()).add(r["ticker"] + suffix)
    sector_bars = pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"}) \
        .with_columns(pl.col("date").cast(pl.Date))
    bars = load_stock_bars(start - timedelta(days=30))
    print(f"  个股 {bars.height} 行 / {bars['symbol'].n_unique()} 只 | "
          f"指数突破 {idx_bo.height} | 板块突破 {sec_bo.height} | "
          f"个股突破 {stk_bo.height}  ({time.time()-t0:.0f}s)", flush=True)

    bench_path = ROOT / "data" / "benchmark_index_daily.parquet"
    bench = (pl.read_parquet(bench_path)
             .with_columns(pl.col("date").cast(pl.Date))
             .filter(pl.col("symbol") == "000300.SH")) if bench_path.exists() else None

    GROUPS = {
        "full": dict(use_index=True, use_sector=True, use_stock=True, use_exits=True),
        "no-index": dict(use_index=False, use_sector=True, use_stock=True, use_exits=True),
        "no-sector": dict(use_index=True, use_sector=False, use_stock=True, use_exits=True),
        "no-stock": dict(use_index=True, use_sector=True, use_stock=False, use_exits=True),
        "no-exit": dict(use_index=True, use_sector=True, use_stock=True, use_exits=False),
        "no-index-exit": dict(use_index=True, use_sector=True, use_stock=True,
                              use_exits=True, use_index_exit=False),
        "no-stock-exit": dict(use_index=True, use_sector=True, use_stock=True,
                              use_exits=True, use_stock_exit=False),
        "stock-exit-verified": dict(use_index=True, use_sector=True, use_stock=True,
                                    use_exits=True, use_stock_exit=True,
                                    stock_exit_verified_only=True),
        "random": dict(use_index=True, use_sector=True, use_stock=True, use_exits=True,
                       random_pick=True),
    }

    results = []
    all_trades = []
    for gname in args.groups.split(","):
        gname = gname.strip()
        if not gname:
            continue
        kw = dict(GROUPS[gname])
        trades, nav_rows = run_backtest(
            bars, sector_bars, idx_bo, sec_bo, stk_bo, regime,
            sector_members, ticker2sector,
            start=start, end=end, capital=args.capital,
            index_window=args.index_window, sector_window=args.sector_window,
            stock_window=args.stock_window, top_sectors=args.top_sectors,
            top_stocks_per_sector=args.top_stocks, max_positions=args.max_positions,
            hold_days=args.hold_days, stop_loss=args.stop_loss,
            seed=args.seed, **kw)
        st = stats(nav_rows, args.capital, bench, start)
        st["组"] = gname
        st["交易数"] = len(trades)
        results.append(st)
        print(f"\n=== {gname} ===")
        for k in ("总收益", "年化", "最大回撤", "夏普", "超额", "超额t", "逐年为正"):
            if k in st:
                v = st[k]
                print(f"  {k:<8} {v:+.4f}" if isinstance(v, float) else f"  {k:<8} {v}")
        print(f"  交易数   {len(trades)}")
        for t in trades:
            all_trades.append({"组": gname, "symbol": t.symbol, "sector": t.sector,
                                "entry_date": t.entry_date, "entry_price": t.entry_price,
                                "exit_date": t.exit_date, "exit_price": t.exit_price,
                                "shares": t.shares, "ret": t.ret, "pnl": t.pnl,
                                "reason": t.reason, "entry_pattern": t.entry_pattern})

    # 汇总
    print(f"\n{'='*90}")
    print(f"{'组':<12} {'交易数':>7} {'总收益':>10} {'年化':>10} {'最大回撤':>10} "
          f"{'夏普':>8} {'超额':>10} {'逐年为正':>10}")
    print("=" * 90)
    for st in results:
        print(f"{st['组']:<12} {st['交易数']:>7} {st['总收益']:>+9.2%} "
              f"{st['年化']:>+9.2%} {st['最大回撤']:>+9.2%} {st['夏普']:>8.3f} "
              f"{st.get('超额', 0):>+9.2%} {st['逐年为正']:>10}")

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / "four_stage_backtest.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    if all_trades:
        pl.DataFrame(all_trades).write_parquet(
            str(out).replace(".parquet", "_trades.parquet"))
    with open(str(out).replace(".parquet", "_summary.json"), "w", encoding="utf-8") as f:
        payload = []
        for st in results:
            d = {k: v for k, v in st.items() if k != "逐年"}
            d["逐年明细"] = [[y, r, dd] for y, r, dd in st.get("逐年", [])]
            payload.append(d)
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

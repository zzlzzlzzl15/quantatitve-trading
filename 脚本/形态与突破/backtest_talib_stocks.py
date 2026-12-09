"""2023 年版形态策略的股票级回测 —— 把 Strategy Lab 模板搬到本仓跑。

## 为什么需要这个脚本

2023 年版 (`.tmp_nested_git/quantmind.git` @ `26e0ed3`) 的 Strategy Lab 给了
4 个形态模板, 但:

- **Strategy Lab 那一层从未迁移进本仓** —— 搜遍 `external/tick-stock-panel/backend`
  没有 `ctx.pattern_entry` / `pattern_scan` / `pattern_exit` 的任何实现;
- **没有任何实证回测产物** —— 那一版只有引擎代码、API、前端面板、4 个模板
  和合成数据测试。所以"2023 年那个日 K 回测回报很高的形态突破策略"
  在本仓**无法直接复现**。

本脚本重建等价能力: 用本仓的形态识别 (9 种入场信号 + 61 种 TA-Lib CDL*)
在**个股**层面驱动一个可回测的组合, 并按 2023 年版的模板口径出结果。

## 时点口径 (与 2023 年版一致)

    T 日**收盘后**识别形态 → T+1 交易日成交 → 持仓吃到 bar [T+1, T+2]

`--fill` 可选 `open` (T+1 开盘成交, 本仓默认口径) 或 `close` (T+1 收盘成交,
2023 年版口径)。两者都不含未来数据。

## 成本

    买入: 佣金 0.03% + 滑点 0.05%
    卖出: 佣金 0.03% + 印花税 0.05% (2023-08 前的 0.1% 按 0.05% 近似) + 滑点 0.05%

    合计 买入 0.08% / 卖出 0.13% —— 单边往返 0.21%

## 策略模板 (照搬 2023 年版的 4 个模板)

| 模板 | 入场 | 出场 | 持仓数 |
|---|---|---|---|
| `entry-signal` | 9 种入场信号形态任一 | 止损 -8% / 止盈 +15% | 权重 0.3 |
| `standard-bullish` | morning_star / hammer / piercing_pattern | 止盈 +10% | 权重 0.5 |
| `entry-exit` | 入场信号形态 | 看跌形态 (TA-Lib bearish) | 权重 0.5 |
| `screen-universe` | 每日扫描全池, 命中者最多 3 只 | 等权持有 | 权重 1/3 |

另加 3 个**对照组**, 用于回答"形态到底有没有信息":
- `buy-and-hold`: 等权买入全池并持有 (基准)
- `random`: 在同样的信号日随机抽同样数量的股票 (排除"只是选股时点好")
- `all-stocks`: 无形态过滤, 每日等权轮换 (排除"只是小市值/高换手暴露")

## 用法

    # 生成信号 (全市场, 2015 起)
    .venv/bin/python 脚本/形态与突破/stock_talib_signals.py --start 2015-01-01

    # 回测
    .venv/bin/python 脚本/形态与突破/backtest_talib_stocks.py \
        --template entry-signal --start 2015-01-01
"""
from __future__ import annotations

import argparse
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

DATA = ROOT / "external" / "tick-stock-panel" / "data" / "kline_daily_enriched"
SIGNALS = ROOT / "reports" / "pattern_events" / "stock_talib_signals.parquet"

# 成本 (见模块 docstring)
FEE_BUY = 0.0003 + 0.0005       # 佣金 + 滑点
FEE_SELL = 0.0008 + 0.0005      # 佣金 + 印花税 + 滑点

# 2023 年版的模板参数
#
# ⚠️ `weight` × `max_positions` 必须 ≤ 1.0 —— 否则就是隐含杠杆。
# 2023 年版的模板本身只放 2~3 只股票 (universe 就那么大), 所以
# `max_position_per_stock=0.4` 是合理的; 搬到全市场后必须重新配平。
TEMPLATE_PARAMS = {
    "entry-signal": {
        "weight": 0.1, "stop_loss": -0.08, "take_profit": 0.15,
        "max_positions": 10, "hold_days": 10, "max_exposure": 1.0,
    },
    "standard-bullish": {
        "weight": 0.1, "stop_loss": None, "take_profit": 0.10,
        "max_positions": 10, "hold_days": 10, "max_exposure": 1.0,
        "keys": ["morning_star", "hammer", "piercing_pattern"],
    },
    "entry-exit": {
        "weight": 0.1, "stop_loss": None, "take_profit": None,
        "max_positions": 10, "hold_days": 20, "max_exposure": 1.0,
    },
    "screen-universe": {
        "weight": 1 / 3, "stop_loss": None, "take_profit": None,
        "max_positions": 3, "hold_days": 10, "max_exposure": 1.0,
    },
    "buy-and-hold": {
        "weight": 1 / 20, "stop_loss": None, "take_profit": None,
        "max_positions": 20, "hold_days": 9999, "max_exposure": 1.0,
    },
    "random": {
        "weight": 0.1, "stop_loss": -0.08, "take_profit": 0.15,
        "max_positions": 10, "hold_days": 10, "max_exposure": 1.0,
    },
    "all-stocks": {
        "weight": 1 / 20, "stop_loss": None, "take_profit": None,
        "max_positions": 20, "hold_days": 10, "max_exposure": 1.0,
    },
}

# 形态优先级 —— **故意保持中性** (全部同优先级 50)。
#
# 为什么不按"事件检验出的显著形态"排优先级?
# 因为那是**全样本**挖出来的 —— 本仓已经踩过 3 次 "全样本最优 → walk-forward
# 转负" 的坑 (动量 / 持有期 / 波动阈值)。用全样本显著性排序 = 把样本内噪声
# 写进策略, 回测结果必然乐观。
#
# 想用形态优先级时, 必须走 walk-forward: 每一年的优先级只用该年**之前**的
# 数据定 (见 walkforward 脚本), 绝不能用全样本。
SIGNAL_PRIORITY: dict[str, int] = {}


def signal_priority_map() -> dict[str, int]:
    """形态 → 优先级 (数字越小越优先)。默认为空 ⇒ 全部同优先级。"""
    return SIGNAL_PRIORITY
LIMIT_UP_PCT = 9.8
LIMIT_DOWN_PCT = 9.8


@dataclass
class Position:
    symbol: str
    entry_price: float
    entry_date: date
    shares: int
    stop: float | None = None
    take: float | None = None
    max_exit_date: date | None = None
    entry_signal: str = ""


@dataclass
class Trade:
    symbol: str
    entry_date: date
    entry_price: float
    exit_date: date
    exit_price: float
    shares: int
    pnl: float
    ret: float
    hold_days: int
    exit_reason: str
    signal: str


def load_bars(start: date, end: date | None, symbols: list[str] | None = None) -> pl.DataFrame:
    """加载日K (date 分区扫描, 谓词下推)。"""
    import glob
    frames = []
    for path in sorted(glob.glob(str(DATA / "date=*" / "part.parquet"))):
        d = path.split("date=")[1].split("/")[0]
        if d < start.isoformat():
            continue
        if end and d > end.isoformat():
            break
        q = pl.scan_parquet(path).select([
            "symbol", "date", "open", "high", "low", "close", "volume", "amount"])
        if symbols:
            q = q.filter(pl.col("symbol").is_in(symbols))
        frames.append(q.collect())
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed").sort(["symbol", "date"])
    return df.filter(
        pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$")
    )


def build_signal_index(sig: pl.DataFrame, template: str,
                       params: dict) -> pl.DataFrame:
    """按模板筛出**入场**信号 (含可选的看跌出场信号)。"""
    if template == "entry-signal":
        sel = sig.filter(pl.col("kind") == "entry")
    elif template == "standard-bullish":
        sel = sig.filter(
            (pl.col("kind") == "standard")
            & pl.col("pattern").is_in(params["keys"]))
    elif template == "entry-exit":
        sel = sig.filter(pl.col("kind") == "entry")
    elif template == "screen-universe":
        sel = sig.filter(pl.col("kind") == "entry")
    else:
        return pl.DataFrame()
    # ⚠️ 必须保留 `kind` 与 `direction` —— entry-exit 模板要用看跌形态做出场信号
    return sel.select(["symbol", "date", "kind", "pattern", "direction"])


def target_guess(equity: float, weight: float, cash: float) -> float:
    """本次拟买入金额 (受可用现金约束)。"""
    t = equity * weight
    return min(t, cash) if cash > 0 else 0.0


def load_regime_map() -> dict[date, str]:
    """大盘状态 (S1 下跌中 / S2 缩量见底 / S3 准备反弹 / S4 形态突破 /
    S5 趋势中 / S6a 顶部预警 / S6 见顶趋势结束)。

    数据来源: `reports/market_regime/regime_daily.csv` —— 本仓既有的大盘
    状态判定 (基于三大指数的形态), **不含未来数据** (状态在 T 日收盘确认,
    T+1 生效)。
    """
    path = ROOT / "reports" / "market_regime" / "regime_daily.csv"
    if not path.exists():
        return {}
    df = pl.read_csv(path, try_parse_dates=True)
    if df.schema.get("date") != pl.Date:
        df = df.with_columns(pl.col("date").cast(pl.Date))
    return dict(zip(df["date"].to_list(), df["state"].to_list()))


# 大盘状态 → 允许的形态策略打法
#
# 依据本仓已建立的结论:
#   - S5 趋势中 (板块指数 10 日 -1.14%, t=-50.78) 是**最差**状态 → 追高稳定亏损
#   - S6a / S6 是顶部预警与见顶 → 必须回避
#   - S2 / S3 是缩量见底与准备反弹 → 底部形态有效
#   - S4 形态突破 → 突破卡有效
#
# `None` = 该状态下**不做形态入场**。
REGIME_PLAYBOOK: dict[str, bool] = {
    "S1_下跌中": False,
    "S2_缩量见底": True,
    "S3_准备反弹": True,
    "S4_形态突破": True,
    "S5_趋势中": False,
    "S6a_顶部预警": False,
    "S6_见顶趋势结束": False,
}


def backtest(
    bars: pl.DataFrame,
    sig: pl.DataFrame,
    template: str,
    params: dict,
    cash0: float = 100_000.0,
    fill: str = "open",
    start: date | None = None,
    end: date | None = None,
    seed: int = 20240101,
    exit_sig: pl.DataFrame | None = None,
    regime_map: dict[date, str] | None = None,
    use_regime: bool = False,
) -> tuple[list[Trade], list[dict], pl.DataFrame]:
    """组合级回测主循环 (逐日推进)。

    时点纪律: T 日收盘的信号 → T+1 日**成交**。

    参数
    ----
    sig     : 入场信号 (由 build_signal_index 按模板筛出)
    exit_sig: 出场信号 (entry-exit 模板的看跌形态) —— **必须**从全量信号里取,
              不能从已筛过的 `sig` 里取 (那里只有入场信号)。
    regime_map / use_regime:
              大盘状态过滤。`regime_map` 是 date → 状态 的映射;
              `use_regime=True` 时, 只在 `REGIME_PLAYBOOK` 允许的状态下开新仓。
              ⚠️ 状态是 T 日收盘确认的, 所以这里用 **d-1 的状态** 决定 d 日
              能不能开仓 (T 日收盘确认 → T+1 生效), 与入场时点一致。
    """
    import random

    rng = random.Random(seed)

    # ── 按日期组织 bar ──
    bars = bars.sort(["date", "symbol"])
    dates = sorted(bars["date"].unique().to_list())
    if start:
        dates = [d for d in dates if d >= start]
    if end:
        dates = [d for d in dates if d <= end]

    # date -> [(symbol, o,h,l,c,prev_close)]
    by_date: dict[date, dict[str, tuple]] = {}
    for row in bars.iter_rows(named=True):
        by_date.setdefault(row["date"], {})[row["symbol"]] = (
            row["open"], row["high"], row["low"], row["close"],
            row["volume"], row["amount"])
    # 前收盘 (用于涨跌停判定)
    prev_close: dict[str, float] = {}

    # ── 信号按日期索引 ──
    sig_by_date: dict[date, list[tuple[str, str]]] = {}
    if not sig.is_empty():
        for row in sig.select(["date", "symbol", "pattern"]).iter_rows(named=True):
            sig_by_date.setdefault(row["date"], []).append(
                (row["symbol"], row["pattern"]))
    # 看跌形态 (entry-exit 的出场信号)
    bearish_by_date: dict[date, set[str]] = {}
    if template == "entry-exit" and exit_sig is not None and not exit_sig.is_empty():
        bs = exit_sig.filter((pl.col("kind") == "standard")
                             & (pl.col("direction") == "bearish"))
        for row in bs.select(["date", "symbol"]).iter_rows(named=True):
            bearish_by_date.setdefault(row["date"], set()).add(row["symbol"])

    # 全部可交易标的 (用于基准 / screen-universe)
    all_syms = sorted(bars["symbol"].unique().to_list())

    cash = cash0
    positions: dict[str, Position] = {}
    trades: list[Trade] = []
    nav_rows: list[dict] = []
    pending: list[tuple[str, str, str]] = []   # (symbol, signal, 计划成交日)

    max_pos = params["max_positions"]
    weight = params["weight"]
    hold_days = params["hold_days"]
    stop_loss = params.get("stop_loss")
    take_profit = params.get("take_profit")
    # 总敞口上限 (默认 1.0 = 不加杠杆)
    max_exposure = params.get("max_exposure", 1.0)

    for di, d in enumerate(dates):
        bar_map = by_date.get(d, {})
        prev_date = dates[di - 1] if di > 0 else None

        # 看跌形态出场: 用**昨日**收盘确认的看跌信号 (T 日确认 → T+1 卖出),
        # 与入场口径严格一致 (不在确认当日同一根 K 线上成交)。
        bearish_today: set[str] = set()
        if template == "entry-exit":
            bearish_today = bearish_by_date.get(prev_date, set()) if prev_date else set()

        # ── 1) 卖出 (止损/止盈/到期/看跌形态) ──
        for sym in list(positions.keys()):
            pos = positions[sym]
            b = bar_map.get(sym)
            if b is None:
                continue
            o, h, l, c, _v, _amt = b
            reason = None
            px = None
            # 止损 / 止盈: 用**日内极值**判定 (成交价 = 触发价)
            if stop_loss is not None and pos.stop is not None:
                if l <= pos.stop:
                    reason, px = "stop_loss", pos.stop
            if reason is None and take_profit is not None and pos.take is not None:
                if h >= pos.take:
                    reason, px = "take_profit", pos.take
            # 看跌形态出场 (昨日收盘确认 → 今日卖出)
            if reason is None and template == "entry-exit":
                if sym in bearish_today:
                    reason, px = "bearish_pattern", c
            # 到期平仓
            if reason is None and pos.max_exit_date and d >= pos.max_exit_date:
                reason, px = "max_hold", c
            if reason is None:
                continue
            if px is None:
                px = c
            # ⚠️ 停牌/退市 → 当日收盘为 0, 不可成交 (顺延到下一个能成交的交易日)
            if px <= 0:
                continue
            # 跌停不能卖 → 顺延
            pc = prev_close.get(sym)
            if pc and pc > 0 and (pc - px) / pc * 100 >= LIMIT_DOWN_PCT - 0.3:
                continue
            gross = px * pos.shares
            fee = gross * FEE_SELL
            cash += gross - fee
            trades.append(Trade(
                symbol=sym, entry_date=pos.entry_date, entry_price=pos.entry_price,
                exit_date=d, exit_price=px, shares=pos.shares,
                pnl=gross - fee - pos.entry_price * pos.shares,
                ret=px / pos.entry_price - 1.0,
                hold_days=(d - pos.entry_date).days,
                exit_reason=reason, signal=pos.entry_signal))
            del positions[sym]

        # ── 2) 买入 (T+1 成交; pending 里是 T 日收盘登记的信号) ──
        ready = [p for p in pending if p[2] == d]
        pending = [p for p in pending if p[2] != d]
        # ⚠️ **选择顺序必须无偏**: 早先按 `pending` 的原始顺序 (= 信号表的
        # symbol 排序) 成交, 结果 98% 的交易落在 `000xxx` (深市主板代码排最前)
        # —— 这是纯粹的**代码前缀偏误**, 不是形态选股能力。
        # 现在改成: 按形态优先级排序, 同优先级内**随机**打散 (seed 可复现),
        # 于是"选哪只"不再带系统偏误, 剩下的差异才是形态本身的信息。
        ready.sort(key=lambda x: (SIGNAL_PRIORITY.get(x[1], 99),))
        # 同优先级内随机打散 (Fisher-Yates, 用同一个 rng)
        for i in range(len(ready) - 1, 0, -1):
            j = rng.randint(0, i)     # random.randint 两端都含, 必须用 i 而非 i+1
            ready[i], ready[j] = ready[j], ready[i]
        for sym, signal, _d in ready:
            if sym in positions:
                continue
            if len(positions) >= max_pos:
                continue
            b = bar_map.get(sym)
            if b is None:
                continue
            o, h, l, c, _v, _amt = b
            px = o if fill == "open" else c
            pc = prev_close.get(sym)
            if not pc:
                continue
            # 一字涨停不能买
            if (px - pc) / pc * 100 >= LIMIT_UP_PCT - 0.3:
                continue
            # 总敞口上限 (含本次) —— 没有上限的话, weight × max_positions
            # 超过 100% 就是隐含杠杆, 回测结果不可比。
            equity_now = cash + sum(
                p.entry_price * p.shares for p in positions.values())
            gross_now = sum(
                p.entry_price * p.shares for p in positions.values())
            if equity_now > 0:
                want = target_guess(equity_now, weight, cash)
                if (gross_now + want) > equity_now * max_exposure:
                    continue
            # 目标金额 = **当前净值** × 单仓权重 (2023 年版的语义是"总仓位的
            # 百分比", 不是"初始资金的百分比")。
            # ⚠️ 早先写成 `cash0 * weight` (初始资金) → 10 个仓位 × 30% 初始
            #   资金 = 需要 300% 杠杆, 实际只能买 3 只, 其余信号全部错过,
            #   回测结果完全失真 (净值 -35% 而逐笔平均 +0.35%)。
            target = equity_now * weight
            if target > cash:
                target = cash
            if target <= 0:
                continue
            # ⚠️ 停牌/退市的股票会出现 open=0 或 close=0 —— 除零会崩掉整个回测
            #    (实测 walk-forward 训练段崩在 ZeroDivisionError)。
            #    零价 = 当日不可成交, 直接跳过。
            if px <= 0:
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
            pos = Position(
                symbol=sym, entry_price=px, entry_date=d, shares=shares,
                stop=(px * (1 + stop_loss)) if stop_loss is not None else None,
                take=(px * (1 + take_profit)) if take_profit is not None else None,
                max_exit_date=(d + timedelta(days=int(hold_days * 1.5) + 3)
                               if hold_days < 9999 else None),
                entry_signal=signal,
            )
            positions[sym] = pos

        # ── 3) 登记当日信号 (T 日收盘) → T+1 成交 ──
        # ⚠️ 大盘状态过滤: 用 **d-1 的状态** (T-1 收盘确认 → T 日生效),
        #    与入场时点一致 (不在 T 日收盘用刚确认的状态开 T+1 的仓)。
        today_sigs = sig_by_date.get(d, [])
        if use_regime and regime_map is not None:
            state = regime_map.get(prev_date) if prev_date else None
            if state is None or not REGIME_PLAYBOOK.get(state, False):
                today_sigs = []
        if di + 1 < len(dates):
            nxt = dates[di + 1]
            if template == "screen-universe":
                # 每日扫描全池, 命中者最多 max_pos 只 (等权)
                picks = []
                for sym, signal in today_sigs:
                    if sym not in picks and len(picks) < max_pos:
                        picks.append(sym)
                for sym in picks:
                    pending.append((sym, "screen", nxt))
            elif template == "random":
                # ⚠️ 对照组必须与真实策略**结构相同**: 同样的信号日、同样的
                # 候选池、同样的持仓数上限、同样的止损/止盈 —— 只把"选哪只"
                # 换成随机。早先的写法是每天从候选池随机抽满 max_pos 只, 而
                # 真实策略靠 `sym not in positions` 自然去重 —— 两者换手率
                # 差了一个数量级, 对照不公平 (随机组的成本是真实组的 10 倍)。
                pool = [s for s, _ in today_sigs if s not in positions]
                if pool:
                    k = min(max_pos, len(pool))
                    chosen = rng.sample(pool, k)
                    for sym in chosen:
                        pending.append((sym, "random", nxt))
            elif template == "buy-and-hold":
                if di == 0 and nxt:
                    for sym in all_syms[:max_pos]:
                        pending.append((sym, "bhold", nxt))
            elif template == "all-stocks":
                if di % 10 == 0:
                    for sym in all_syms[:max_pos]:
                        pending.append((sym, "all", nxt))
            else:
                # 真实策略: 当天所有命中形态的股票都登记 (次日按持仓上限择优成交)
                # ⚠️ 必须限量, 否则 pending 会无界累积 (2015 年某日可有上万信号)
                if len(pending) < max_pos * 20:
                    for sym, signal in today_sigs:
                        if sym not in positions:
                            pending.append((sym, signal, nxt))
        # ── 4) 记净值 (持仓按**当日收盘价**估值, 不是成本价) ──
        mkt = 0.0
        for sym, pos in positions.items():
            b = bar_map.get(sym)
            px = b[3] if b else pos.entry_price     # 当日收盘价
            if px <= 0:                            # 停牌/退市 → 用成本价估值
                px = pos.entry_price
            mkt += px * pos.shares
        nav_rows.append({
            "date": d, "cash": cash, "market_value": mkt,
            "nav": cash + mkt, "n_positions": len(positions),
        })

        # ── 5) 更新前收盘 ──
        for sym, b in bar_map.items():
            prev_close[sym] = b[3]

    # 收尾: 强制平掉剩余持仓 (按最后一日收盘)
    if dates:
        last = dates[-1]
        for sym, pos in positions.items():
            b = by_date.get(last, {}).get(sym)
            px = b[3] if b else pos.entry_price
            if px <= 0:                            # 停牌/退市 → 用成本价估值
                px = pos.entry_price
            gross = px * pos.shares
            cash += gross - gross * FEE_SELL
            trades.append(Trade(
                symbol=sym, entry_date=pos.entry_date, entry_price=pos.entry_price,
                exit_date=last, exit_price=px, shares=pos.shares,
                pnl=gross - gross * FEE_SELL - pos.entry_price * pos.shares,
                ret=px / pos.entry_price - 1.0,
                hold_days=(last - pos.entry_date).days,
                exit_reason="final", signal=pos.entry_signal))
        positions.clear()

    nav = pl.DataFrame(nav_rows) if nav_rows else pl.DataFrame()
    return trades, nav_rows, nav


def load_benchmark(start: date, end: date | None) -> pl.DataFrame:
    """基准指数日K (沪深300 / 中证500 / 三大指数)。"""
    path = ROOT / "data" / "benchmark_index_daily.parquet"
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(path).with_columns(pl.col("date").cast(pl.Date))
    if end:
        df = df.filter(pl.col("date") <= end)
    return df.filter(pl.col("date") >= start)


def align_benchmark(nav: pl.DataFrame, bench: pl.DataFrame,
                    symbol: str = "000300.SH") -> pl.DataFrame:
    """把基准对齐到净值日期 → 算出超额收益序列。"""
    if nav.is_empty() or bench.is_empty():
        return pl.DataFrame()
    b = bench.filter(pl.col("symbol") == symbol).select(
        pl.col("date"), pl.col("close").alias("bclose")).sort("date")
    joined = nav.select("date", "nav").join(b, on="date", how="inner")
    if joined.height < 2:
        return pl.DataFrame()
    nav0 = float(joined["nav"][0])
    b0 = float(joined["bclose"][0])
    joined = joined.with_columns(
        (pl.col("nav") / nav0).alias("snav"),
        (pl.col("bclose") / b0).alias("bnav"),
    )
    return joined.with_columns(
        (pl.col("snav") / pl.col("bnav") - 1.0).alias("excess")
    )


def stats_from_nav(nav: pl.DataFrame, cash0: float,
                    excess: pl.DataFrame | None = None) -> dict:
    """净值 → 绩效指标。"""
    if nav.is_empty():
        return {}
    r = nav["nav"].to_numpy().astype(float)
    years = max((r[-1] / r[0]) ** (365.0 / max((nav["date"][-1] - nav["date"][0]).days, 1)) - 1, -0.999)
    rets = np.diff(r) / r[:-1]
    rets = rets[np.isfinite(rets)]
    sharpe = rets.mean() / rets.std() * math.sqrt(252) if rets.std() > 0 else 0.0
    # 最大回撤: 直接用净值序列 (峰值 → 谷底)
    peak = np.maximum.accumulate(r)
    dd = float((r / peak - 1.0).min())
    # t 统计 (日收益均值 / 标准误)
    t = rets.mean() / (rets.std() / math.sqrt(len(rets))) if len(rets) > 2 and rets.std() > 0 else 0.0
    out = {
        "总收益": r[-1] / r[0] - 1,
        "年化": years,
        "最大回撤": dd,
        "夏普": sharpe,
        "日收益t": t,
        "年化波动": rets.std() * math.sqrt(252) if len(rets) else 0.0,
        "交易日数": len(rets),
    }
    if excess is not None and not excess.is_empty():
        er = excess["excess"].to_numpy().astype(float)
        out["基准"] = "沪深300"
        out["基准同期"] = float(excess["bnav"][-1] / excess["bnav"][0] - 1)
        out["超额"] = float(excess["snav"][-1] / excess["bnav"][-1] - 1)
        ediff = np.diff(er)
        ediff = ediff[np.isfinite(ediff)]
        out["超额t"] = (ediff.mean() / (ediff.std() / math.sqrt(len(ediff)))
                        if len(ediff) > 2 and ediff.std() > 0 else 0.0)
        out["超额年化"] = float((1 + er[-1]) ** (365.0 / max(
            (excess["date"][-1] - excess["date"][0]).days, 1)) - 1)
    return out


def yearly_table(nav: pl.DataFrame, cash0: float) -> pl.DataFrame:
    if nav.is_empty():
        return pl.DataFrame()
    df = nav.with_columns(pl.col("date").dt.year().alias("year"))
    rows = []
    for y, g in df.group_by("year"):
        r0, r1 = g["nav"][0], g["nav"][-1]
        # 年内最大回撤 (基于净值序列本身, 不是收益率序列)
        rr = g["nav"].to_numpy().astype(float)
        peak = np.maximum.accumulate(rr)
        dd = float((rr / peak - 1.0).min())
        rows.append({"year": y[0], "收益": r1 / r0 - 1, "回撤": dd})
    return pl.DataFrame(rows).sort("year")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="entry-signal",
                    choices=list(TEMPLATE_PARAMS.keys()))
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--cash", type=float, default=100_000.0)
    ap.add_argument("--fill", choices=["open", "close"], default="open",
                    help="T+1 成交价: open=本仓默认口径, close=2023 年版口径")
    ap.add_argument("--signals", default=None)
    ap.add_argument("--seed", type=int, default=20240101)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--regime", action="store_true",
                    help="启用大盘状态过滤 (只在本仓 REGIME_PLAYBOOK 允许的状态下开仓)")
    args = ap.parse_args()

    t0 = time.time()
    params = TEMPLATE_PARAMS[args.template]
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else None

    sig_path = Path(args.signals) if args.signals else SIGNALS
    if not sig_path.exists():
        print(f"❌ 信号文件不存在: {sig_path}\n"
              f"   先跑: .venv/bin/python 脚本/形态与突破/stock_talib_signals.py "
              f"--start {args.start}")
        return
    sig_all = pl.read_parquet(sig_path).with_columns(
        pl.col("date").cast(pl.Date))

    sig = build_signal_index(sig_all, args.template, params)
    syms = sorted(set(sig["symbol"].to_list())) if not sig.is_empty() else []
    if args.template in ("buy-and-hold", "all-stocks"):
        syms = []
    if args.template == "entry-exit":
        # 出场信号来自全量看跌形态 → 持仓标的必须覆盖**所有**可能出现看跌形态的股票
        syms = sorted(set(sig["symbol"].to_list()) | set(
            sig_all.filter((pl.col("kind") == "standard")
                           & (pl.col("direction") == "bearish"))["symbol"].to_list()))
    print(f"模板 {args.template} | 信号 {sig.height} 条 | 标的 {len(syms)} 只 "
          f"| {args.start} ~ {args.end or '最新'} | 成交 T+1 {args.fill}", flush=True)

    bars = load_bars(start, end, syms if syms else None)
    if args.template in ("buy-and-hold", "all-stocks"):
        # 基准/对照组需要全池 → 取全市场日K
        bars = load_bars(start, end, None)
    print(f"  日K {bars.height} 行, {bars['symbol'].n_unique()} 只, "
          f"{time.time()-t0:.0f}s", flush=True)

    trades, nav_rows, nav = backtest(
        bars, sig, args.template, params, cash0=args.cash, fill=args.fill,
        start=start, end=end, seed=args.seed,
        exit_sig=sig_all if args.template == "entry-exit" else None,
        regime_map=load_regime_map() if args.regime else None,
        use_regime=args.regime)

    bench = load_benchmark(start, end)
    excess = align_benchmark(nav, bench) if not bench.is_empty() else pl.DataFrame()

    st = stats_from_nav(nav, args.cash, excess)
    print(f"\n=== {args.template} ===")
    for k, v in st.items():
        print(f"  {k:<10} {v:>12.4f}" if isinstance(v, float) else f"  {k:<10} {v}")
    print(f"  交易数     {len(trades):>12}")

    if not nav.is_empty():
        yt = yearly_table(nav, args.cash)
        if not excess.is_empty():
            ex_y = excess.with_columns(
                pl.col("date").dt.year().alias("year"))
            bm = ex_y.group_by("year").agg([
                pl.col("snav").last().alias("s"),
                pl.col("bnav").last().alias("b"),
            ]).with_columns((pl.col("s") / pl.col("b") - 1).alias("超额"))
            yt = yt.join(bm.select(["year", "超额"]), on="year", how="left")
        print("\n逐年:")
        print(yt)
        pos_years = int((yt["收益"] > 0).sum())
        print(f"  逐年为正: {pos_years}/{yt.height}")
        if "超额" in yt.columns:
            print(f"  超额为正: {int((yt['超额'] > 0).sum())}/{yt.height}")

    if trades:
        td = pl.DataFrame([{
            "symbol": t.symbol, "entry_date": t.entry_date,
            "entry_price": t.entry_price, "exit_date": t.exit_date,
            "exit_price": t.exit_price, "shares": t.shares,
            "pnl": t.pnl, "ret": t.ret, "hold_days": t.hold_days,
            "exit_reason": t.exit_reason, "signal": t.signal,
        } for t in trades])
        print("\n按信号:")
        print(td.group_by("signal").agg([
            pl.len().alias("n"),
            pl.col("ret").mean().alias("平均收益"),
            (pl.col("ret") > 0).mean().alias("胜率"),
            pl.col("hold_days").mean().alias("持有天数"),
        ]).sort("n", descending=True).head(25))
        print("\n按出场原因:")
        print(td.group_by("exit_reason").agg([
            pl.len().alias("n"),
            pl.col("ret").mean().alias("平均收益"),
            (pl.col("ret") > 0).mean().alias("胜率"),
        ]).sort("n", descending=True))

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / f"tb_{args.template}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    if nav_rows:
        pl.DataFrame(nav_rows).write_parquet(out)
    if not excess.is_empty():
        excess.write_parquet(str(out).replace(".parquet", "_excess.parquet"))
    if trades:
        td.write_parquet(str(out).replace(".parquet", "_trades.parquet"))
    with open(str(out).replace(".parquet", "_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"template": args.template, "stats": st,
                   "n_trades": len(trades), "fill": args.fill,
                   "start": args.start, "end": args.end,
                   "seed": args.seed}, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

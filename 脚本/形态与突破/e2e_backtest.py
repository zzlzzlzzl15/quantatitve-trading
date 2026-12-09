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
  .venv/bin/python -m quantlab.patterns.e2e_backtest --start 2022-06-01
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
CONSTITUENTS = ROOT / "data" / "sector_index" / "constituents.parquet"
REGIME_CSV = ROOT / "reports" / "market_regime" / "regime_daily.csv"
SECTOR_EVENTS = ROOT / "reports" / "pattern_events" / "sector_events.parquet"
SECTOR_BREAKOUTS = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
DATA = ROOT / "external" / "tick-stock-panel" / "data"

FEE_BUY = 0.0003
FEE_SELL = 0.0008 + 0.0005      # 佣金+印花税+滑点
TOP_SECTORS = 3
TOP_STOCKS_PER_SECTOR = 2
MAX_POSITIONS = 5
HOLD_DAYS = 10
STOP_LOSS = -0.07
# 形态突破信号的有效窗口 (交易日): 突破后第 N 个交易日内仍可作为入场依据
PATTERN_SIGNAL_TTL = 10
# 个股层回避信号窗口: 个股突破双顶后多少天内不再买入
STOCK_AVOID_TTL = 10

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


def load_pattern_signals(scorecard_json: str | None = None, *,
                         events_path: Path | None = None,
                         weights: dict | None = None,
                         avoid: set | None = None) -> pl.DataFrame:
    """加载板块级颈线突破事件, 并按评分卡标注 (买点 / 回避点 / 无效)。

    只保留**已验证**的 (形态 × 级别) 组合:
      - VALID_BUY_SIGNALS → 该板块有买入信号 (按权重加分)
      - AVOID_SIGNALS      → 该板块应回避 (硬剔除)
      - 其余              → 无统计支撑, 不参与打分

    ⚠️ 事件本身不含未来信息: breakout_date 是收盘确认日, 下单在 T+1 开盘。

    ⚠️ **选择偏误**: 默认白名单是从全样本挖出来的, 2024-2026 占样本 74%,
       所以用它做回测得到的收益是**乐观**的。
       传 `scorecard_json` 则启用 **walk-forward 模式**: 每一年的白名单只用
       该年**之前**的数据挖 (见 scorecard_robustness.py 生成的
       yearly_whitelists.json), 测试年从未参与挑选。

    参数
    ----
    events_path : 事件文件 (默认 v1 的 sector_breakouts.parquet; v2 走 v2 目录)
    weights     : (形态, 级别) → 权重 (默认 v1 评分卡)
    avoid       : (形态, 级别) 集合 (默认 v1 评分卡)
    """
    from quantlab.patterns.signal_scorecard import (
        AVOID_SIGNALS, VALID_BUY_SIGNALS,
    )
    weights = VALID_BUY_SIGNALS if weights is None else weights
    avoid = AVOID_SIGNALS if avoid is None else avoid
    events_path = Path(events_path) if events_path else SECTOR_BREAKOUTS
    if not events_path.exists():
        return pl.DataFrame()

    ev = pl.read_parquet(events_path)
    if "breakout_date" not in ev.columns:
        return pl.DataFrame()
    ev = ev.with_columns(pl.col("breakout_date").cast(pl.Date))

    # ⚠️ 分数的横截面分位必须在**全部**形态事件上算, 不能只在白名单子集上 ——
    #    否则排名是相对于一个被筛过的子集, 分数含义会随白名单漂移。
    from quantlab.patterns.shape_score import add_shape_scores
    ev = add_shape_scores(ev)

    if scorecard_json:
        yearly = json.loads(Path(scorecard_json).read_text(encoding="utf-8"))
        # 逐年白名单: key = "形态|级别"
        def _kind_wf(p: str, s: str, y: int) -> str:
            wl = yearly.get(str(y))
            if not wl:
                return "none"
            key = f"{p}|{s}"
            if key in wl.get("buy", []):
                return "buy"
            if key in wl.get("avoid", []):
                return "avoid"
            return "none"

        def _weight_wf(p: str, s: str, y: int) -> float:
            wl = yearly.get(str(y))
            if not wl:
                return 0.0
            key = f"{p}|{s}"
            return float(weights.get((p, s), 0.0)) if key in wl.get("buy", []) else 0.0

        ev = ev.with_columns(pl.col("breakout_date").dt.year().alias("ev_year"))
        ev = ev.with_columns(
            pl.struct(["pattern", "scale", "ev_year"]).map_elements(
                lambda d: _kind_wf(d["pattern"], d["scale"], d["ev_year"]),
                return_dtype=pl.Utf8).alias("signal_kind"),
            pl.struct(["pattern", "scale", "ev_year"]).map_elements(
                lambda d: _weight_wf(d["pattern"], d["scale"], d["ev_year"]),
                return_dtype=pl.Float64).alias("weight"),
        ).drop("ev_year")
    else:
        def _kind(p: str, s: str) -> str:
            if (p, s) in weights:
                return "buy"
            if (p, s) in avoid:
                return "avoid"
            return "none"

        ev = ev.with_columns(
            pl.struct(["pattern", "scale"]).map_elements(
                lambda d: _kind(d["pattern"], d["scale"]), return_dtype=pl.Utf8
            ).alias("signal_kind")
        )
        # 买点权重来自评分卡 (唯一来源)
        ev = ev.with_columns(
            pl.struct(["pattern", "scale"]).map_elements(
                lambda d: float(weights.get((d["pattern"], d["scale"]), 0.0)),
                return_dtype=pl.Float64,
            ).alias("weight")
        )
    ev = ev.filter(pl.col("signal_kind") != "none")
    return ev



def load_regime_map() -> dict[date, str]:
    reg = pl.read_csv(REGIME_CSV, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))
    return dict(zip(reg["date"], reg["state"]))


def load_stock_avoid() -> pl.DataFrame:
    """加载个股层已验证的回避信号 (顶部形态突破)。

    个股层与板块层结论**相反**: 个股层没有任何可用的底部形态买点
    (所有底部形态突破都显著跑输市场), 但个股层的双顶是有效的回避信号
    (major 10日 -0.71% t=-9.50, grand 10日 -1.85% t=-7.57)。

    所以这里只提供"剔除", 不提供"加分"。
    """
    from quantlab.patterns.stock_signal_scorecard import STOCK_AVOID_SIGNALS
    path = ROOT / "reports" / "pattern_events" / "stock_breakouts.parquet"
    if not path.exists() or not STOCK_AVOID_SIGNALS:
        return pl.DataFrame()
    ev = pl.read_parquet(path).select(
        ["symbol", "pattern", "scale", "breakout_date"])
    ev = ev.with_columns(pl.col("breakout_date").cast(pl.Date))
    keys = pl.DataFrame(
        [{"pattern": p, "scale": s} for p, s in STOCK_AVOID_SIGNALS],
        schema={"pattern": pl.Utf8, "scale": pl.Utf8})
    return ev.join(keys, on=["pattern", "scale"], how="inner")


def load_sectors() -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET).rename({"thscode": "symbol"})
    return df.with_columns(pl.col("date").cast(pl.Date)).sort(["symbol", "date"])


def benchmark_stats(sectors: pl.DataFrame, start: date, end: date) -> dict:
    """同期「全市场等权板块」基准 —— 策略必须跑赢它才算有意义。

    策略大量时间持有现金 (S1 状态空仓), 所以只看绝对收益会高估;
    必须和同期市场的等权表现比。
    """
    df = sectors.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    daily = df.group_by("date").agg(pl.col("close").mean().alias("c")).sort("date")
    c = daily["c"].to_list()
    if len(c) < 2:
        return {}
    idx = [c[0]]
    for i in range(1, len(c)):
        idx.append(idx[-1] * c[i] / c[i - 1])
    peak, mdd = idx[0], 0.0
    for v in idx:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    rets = [idx[i] / idx[i - 1] - 1 for i in range(1, len(idx))]
    vol = statistics.stdev(rets) * (252 ** 0.5) if len(rets) > 1 else 0.0
    sharpe = (statistics.mean(rets) * 252) / vol if vol else 0.0
    total = idx[-1] / idx[0] - 1
    return {"total": total, "ann": (1 + total) ** (252 / len(idx)) - 1,
            "mdd": mdd, "vol": vol, "sharpe": sharpe, "days": len(idx)}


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
                                avoid: set[str],
                                pattern_boost: dict[str, float] | None = None,
                                require_pattern: bool = False) -> pl.DataFrame:
    """单日板块打分 (g 已过滤到 <=day)。返回按分数降序的候选表 (可能为空)。

    用 group_by 一次算完所有板块的指标, 避免逐板块 filter 的 O(n²) 开销。

    pattern_boost: {板块代码: 形态信号加权分} —— 已验证的买点形态突破加分。
    require_pattern: True 时, 没有已验证形态信号的板块直接剔除 (纯形态打法)。
    """
    if g.height == 0:
        return pl.DataFrame({"symbol": [], "name": [], "score": []})

    # 每个板块取截至 day 的最后 120 根 bar
    last = g.group_by("symbol", maintain_order=True).agg([
        pl.col("name").last(),
        pl.col("close").tail(120).alias("c"),
        pl.col("high").tail(120).alias("h"),
    ])
    if last.height == 0:
        return pl.DataFrame({"symbol": [], "name": [], "score": []})

    rows = []
    for r in last.iter_rows(named=True):
        sym = r["symbol"]
        if sym in avoid:
            continue
        boost = (pattern_boost or {}).get(sym, 0.0)
        if require_pattern and boost <= 0:
            continue
        c, hh = r["c"], r["h"]
        # 至少需要 61 根 bar 才算得出 60 日动量; 早期样本不足 120 根时
        # 按实际可用长度计算, 不能直接丢弃 (否则回测前两年空仓)
        if c is None or len(c) < 61 or hh is None or len(hh) < 61:
            continue
        hh120 = max(hh)
        last_c = c[-1]
        if not hh120 or last_c is None:
            continue
        mom20 = last_c / c[-21] - 1 if len(c) > 21 else 0.0
        mom60 = last_c / c[-61] - 1 if len(c) > 61 else 0.0
        dd120 = (hh120 - last_c) / hh120
        if play == "rally":
            score = min(50, dd120 / 0.3 * 50) + max(0, min(50, (mom20 + 0.05) * 500))
        else:
            near_high = max(0, min(40, (1 - dd120) / 0.08 * 40))
            score = max(-20, min(60, mom60 * 300)) + near_high
        # 形态信号加权 (评分卡权重 15~40, 折算成可比的分数增量)
        score += boost * 2.0
        rows.append({"symbol": sym, "name": r["name"], "score": score})

    if not rows:
        return pl.DataFrame({"symbol": [], "name": [], "score": []})
    return pl.DataFrame(rows).sort("score", descending=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-06-01")
    ap.add_argument("--capital", type=float, default=100000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", choices=["momentum", "pattern", "hybrid"], default="hybrid",
                    help="momentum=纯动量(基线); pattern=只买有已验证形态信号的板块; "
                         "hybrid=形态信号加权 + 动量排序")
    ap.add_argument("--stop-loss", type=float, default=None,
                    help="止损比例, 如 -0.07; 默认 -0.07")
    ap.add_argument("--scorecard-json", default=None,
                    help="walk-forward 白名单 JSON (yearly_whitelists.json)。"
                         "不给则用全样本挖的白名单 (含选择偏误)")
    ap.add_argument("--regime-filter-json", default=None,
                    help="逐年状态白名单 JSON (yearly_regime_whitelist.json)。"
                         "给定时, 买点信号只在**该年白名单内的大盘状态**下才生效")
    ap.add_argument("--regime-states", default=None,
                    help="直接指定允许的大盘状态 (逗号分隔, 如 'S3' 或 'S2,S3')。"
                         "买点信号只在这些状态下生效 —— 不走逐年白名单 JSON, "
                         "用于验证「形态只在特定状态下有效」这类结论。"
                         "⚠️ 这是**全样本**观察到的结论, 用它做 walk-forward "
                         "会引入选择偏差, 结论需另行验证。")
    ap.add_argument("--vol-percentile", type=float, default=None,
                    help="只保留突破时板块 20 日波动率处于**历史分位**以上的信号 "
                         "(如 0.6 = 只保留波动率最高的 40%%)。"
                         "分位按**滚动历史**计算: 某年的分位只用该年之前的数据, "
                         "避免未来函数。")
    ap.add_argument("--regime-missing", default="drop", choices=["drop", "pass"],
                    help="白名单缺失的年份 (2022/2023) 怎么处理: "
                         "drop=保守, 不交易 (默认); pass=放行")
    ap.add_argument("--position-sizing", default="equal",
                    choices=["equal", "shape_risk"],
                    help="equal=每笔等额; shape_risk=按形态分数做等风险配置 "
                         "(分数高→预测波动大→仓位小)")
    ap.add_argument("--no-stock-avoid", action="store_true",
                    help="关闭个股层双顶回避过滤 (用于消融检验)")
    ap.add_argument("--selection", default="momentum",
                    choices=["momentum", "contrarian"],
                    help="板块内选股方向: momentum=追高 (v1 默认); "
                         "contrarian=买超跌 (板块形态买点后超跌股 H=40 超额 "
                         "+5.67%%, 5/5 年为正; 追高股只有 +3.02%%, 2/5 年为负)")
    ap.add_argument("--events", default=None,
                    help="板块突破事件文件 (默认 v1 的 sector_breakouts.parquet; "
                         "v2 用 reports/pattern_events/v2/sector_breakouts.parquet)")
    ap.add_argument("--scorecard-module", default=None,
                    help="评分卡模块名 (默认 quantlab.patterns.signal_scorecard; "
                         "v2 用 quantlab.patterns.signal_scorecard_v2)")
    args = ap.parse_args()

    stop_loss = args.stop_loss if args.stop_loss is not None else STOP_LOSS
    start = date.fromisoformat(args.start)
    print(f"加载数据 ... (模式: {args.mode})", flush=True)
    regime_map = load_regime_map()
    sectors = load_sectors()
    cons = pl.read_parquet(CONSTITUENTS)
    stocks = load_stock_bars(start - timedelta(days=250))

    trading_days = sorted(d for d in sectors["date"].unique().to_list() if d >= start)
    # 与个股交易日对齐
    stock_days = set(stocks["date"].unique().to_list())
    trading_days = [d for d in trading_days if d in stock_days]
    print(f"回测区间 {trading_days[0]} ~ {trading_days[-1]}, {len(trading_days)} 个交易日", flush=True)

    # 股票序列字典 (加速)
    print("建立股票索引 ...", flush=True)
    # ⚠️ polars 的 group_by 迭代产出的是**元组键** (('000001.SZ',),),
    #    直接当字符串用会导致 `m in stock_groups` 永远为 False —— 全部选股被跳过。
    stock_groups = {}
    for key, g in stocks.group_by("symbol"):
        sym = key[0] if isinstance(key, tuple) else key
        stock_groups[sym] = g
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

    # 已验证的板块级形态突破信号 (评分卡白名单)
    weights = avoid = None
    if args.scorecard_module:
        import importlib
        mod = importlib.import_module(args.scorecard_module)
        weights = mod.VALID_BUY_SIGNALS
        avoid = mod.AVOID_SIGNALS
    pev = load_pattern_signals(args.scorecard_json,
                               events_path=Path(args.events) if args.events else None,
                               weights=weights, avoid=avoid)

    # ── 波动率过滤 (滚动历史分位, 避免未来函数) ──
    if args.vol_percentile is not None and pev is not None and not pev.is_empty():
        # 用板块自身的 20 日波动率 (日收益绝对值的 20 日均值)
        _sectors = load_sectors()
        _vol = (_sectors.sort(["symbol", "date"])
                .with_columns(
                    (pl.col("close") / pl.col("close").shift(1) - 1)
                    .over("symbol").alias("_r1"))
                .with_columns(
                    pl.col("_r1").abs().rolling_mean(20).over("symbol").alias("_vol20"))
                .select(["symbol", "date", "_vol20"]))
        pev = pev.join(
            _vol,
            left_on=["symbol", "breakout_date"],
            right_on=["symbol", "date"],
            how="left",
        ).drop([c for c in ("symbol_right", "date_right", "date") if c in pev.columns])
        n_before = pev.height
        # 滚动分位: 每一年的阈值只用**该年之前**的 _vol20 分布算
        _years = sorted(pev["breakout_date"].dt.year().unique().to_list())
        _keep = pl.Series([], dtype=pl.Boolean)
        for _y in _years:
            _past = pev.filter(pl.col("breakout_date").dt.year() < _y)["_vol20"].drop_nulls()
            if len(_past) < 100:
                # 历史不足: 该年不过滤 (保守 = 不剔除)
                _thr = None
            else:
                _thr = float(_past.quantile(args.vol_percentile))
            _mask = pev["breakout_date"].dt.year() == _y
            if _thr is None:
                _row = pl.Series([True] * int(_mask.sum()), dtype=pl.Boolean)
            else:
                _row = (pev.filter(_mask)["_vol20"] >= _thr)
            _keep = pl.concat([_keep, _row]) if len(_keep) else _row
        pev = pev.filter(_keep).drop("_vol20")
        print(f"波动率过滤 [{args.vol_percentile:.0%} 分位, 滚动历史]: "
              f"{n_before} → {pev.height} 条", flush=True)

    # ── 状态条件化 (直接指定状态) ──
    if args.regime_states and pev is not None and not pev.is_empty():
        allowed_states = {x.strip().split("_")[0] for x in args.regime_states.split(",") if x.strip()}
        n_before = pev.height
        keep = []
        for r in pev.iter_rows(named=True):
            st = regime_map.get(r["breakout_date"])
            if st is None:
                if args.regime_missing == "pass":
                    keep.append(r)
                continue
            # ⚠️ 状态值形如 "S3_准备反弹" → 截断到下划线之前
            if st.split("_")[0].strip() in allowed_states:
                keep.append(r)
        pev = pl.DataFrame(keep, schema=pev.schema) if keep else pev.clear()
        print(f"状态过滤 [{args.regime_states}]: 形态信号 {n_before} → {pev.height} 条", flush=True)

    # ── 状态条件化: 买点信号只在已验证的大盘状态下生效 ──
    # walk-forward 口径: 每年的状态白名单只用该年之前的数据挖
    # (见 脚本/形态与突破/regime_conditional.py 的 C 部分)
    if args.regime_filter_json and pev is not None and not pev.is_empty():
        rl = json.loads(Path(args.regime_filter_json).read_text(encoding="utf-8"))
        n_before = pev.height

        def _state_ok(kind: str, bd, st: str) -> bool:
            # ⚠️ regime_daily.csv 的状态值形如 "S3_准备反弹", 白名单里是 "S3"
            #    —— 必须先截断到下划线之前, 否则永远匹配不上
            st = st.split("_")[0].strip()
            wl = rl.get(str(bd.year))
            if wl is None:                      # 该年没有白名单
                return args.regime_missing == "pass"
            # ⚠️ signal_kind 是 buy/avoid, 而白名单 JSON 用 bottom/top (形态方向)
            key = {"buy": "bottom", "avoid": "top"}.get(kind, kind)
            allowed = wl.get(key, [])
            return st in allowed

        keep = []
        for r in pev.iter_rows(named=True):
            st = regime_map.get(r["breakout_date"])
            if st is None:
                # 状态缺失: 保守起见按 drop 处理
                if args.regime_missing == "pass":
                    keep.append(r)
                continue
            if _state_ok(r["signal_kind"], r["breakout_date"], st):
                keep.append(r)
        pev = pl.DataFrame(keep, schema=pev.schema) if keep else pev.clear()
        print(f"状态条件化: 形态信号 {n_before} → {pev.height} 条", flush=True)

    # ── 形态分数 (连续) 与等风险仓位 ──
    # 分数只用突破日当天的几何特征 (点时信息), 不含未来数据。
    # 分数→波动率的映射表**按年滚动拟合**: 拟合窗口严格早于应用年份。
    from quantlab.patterns.shape_score import (
        add_forward_vol, fit_vol_lookup, risk_weight,
    )
    sector_vol = add_forward_vol(sectors)
    if pev is not None and not pev.is_empty():
        sv = sector_vol.select(["symbol", pl.col("date").alias("breakout_date"),
                                 "fwd_vol"])
        pev = pev.join(sv, on=["symbol", "breakout_date"], how="left")
    else:
        pev = None
    # 每年一个波动率映射表 (只用该年之前的数据拟合)
    vol_luts: dict[int, dict] = {}
    if pev is not None:
        for yr in sorted({d.year for d in trading_days}):
            tr = pev.filter(pl.col("breakout_date").dt.year() < yr)
            vol_luts[yr] = fit_vol_lookup(tr) if tr.height >= 200 else {}
    if pev is None or pev.is_empty():
        print("⚠️  未找到已验证的形态突破事件, 退化为纯动量模式", flush=True)
        if args.mode == "pattern":
            raise SystemExit("pattern 模式需要 sector_breakouts.parquet")
    else:
        print(f"形态信号: {pev.height} 条已验证事件 "
              f"(买点 {pev.filter(pl.col('signal_kind')=='buy').height}, "
              f"回避 {pev.filter(pl.col('signal_kind')=='avoid').height})", flush=True)

    # 个股层回避信号 (只有"剔除", 没有"加分")
    sev = load_stock_avoid()
    if args.no_stock_avoid:
        sev = pl.DataFrame()
        print("个股回避过滤: 已关闭 (消融检验)", flush=True)
    else:
        print(f"个股回避信号: {sev.height} 条个股突破事件 "
              f"({sev['symbol'].n_unique() if sev.height else 0} 只个股)", flush=True)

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
        # 个股层回避: 近 N 天内突破了个股双顶的标的, 直接从候选池剔除
        # (个股层唯一被验证有效的形态用途 —— 详见 stock_signal_scorecard.py)
        # ⚠️ momentum 模式是**纯基线**: 板块和个股两层形态信号都不用,
        #    这样测出来的差值才是"形态信号"的净贡献
        stock_avoid_now: set[str] = set()
        if sev is not None and sev.height and args.mode != "momentum":
            recent_s = sev.filter(
                (pl.col("breakout_date") <= day)
                & (pl.col("breakout_date") >= day - timedelta(days=STOCK_AVOID_TTL * 2)))
            stock_avoid_now = set(recent_s["symbol"].to_list())

        # ── 1. 持仓管理: 检查止损/到期 (用当日 high/low/close) ──
        to_close = []
        for sym, pos in list(positions.items()):
            g = stock_groups.get(sym)
            r = g.filter(pl.col("date") == day) if g is not None else None
            if r is None or r.height == 0:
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
            # ⚠️ momentum 模式是**纯基线**: 完全不碰任何形态信号 (加/减分都关掉),
            #    用来衡量"形态信号"本身的净贡献
            use_pattern = args.mode in ("pattern", "hybrid")

            avoid = set()
            if use_pattern and ev is not None:
                # 当日及近5日命中顶部形态的板块 (v1 形成日事件)
                recent_avoid = ev.filter(
                    (pl.col("date") <= day) & (pl.col("date") >= day - timedelta(days=10))
                    & (pl.col("pattern").is_in(list(AVOID_PATTERNS))))
                avoid = set(recent_avoid["symbol"].to_list())

            # 已验证的形态突破信号 (近 PATTERN_SIGNAL_TTL 个交易日内)
            pattern_boost: dict[str, float] = {}
            if pev is not None and use_pattern:
                recent = pev.filter(
                    (pl.col("breakout_date") <= day)
                    & (pl.col("breakout_date") >= day - timedelta(days=PATTERN_SIGNAL_TTL * 2))
                    & (pl.col("signal_kind") == "buy"))
                for r in recent.iter_rows(named=True):
                    sym = r["symbol"]
                    # 取该板块最强的一个信号 (权重最高), 不叠加
                    if pattern_boost.get(sym, 0.0) < r["weight"]:
                        pattern_boost[sym] = r["weight"]
                # 已验证的回避形态 → 硬剔除该板块
                recent_avoid_p = pev.filter(
                    (pl.col("breakout_date") <= day)
                    & (pl.col("breakout_date") >= day - timedelta(days=PATTERN_SIGNAL_TTL * 2))
                    & (pl.col("signal_kind") == "avoid"))
                avoid |= set(recent_avoid_p["symbol"].to_list())

            # ⚠️ 必须只喂给打分函数截至 day 的数据 —— 否则会用未来价格选板块 (未来函数)
            sectors_asof = sectors.filter(pl.col("date") <= day)
            sector_scores = compute_sector_scores_day(
                sectors_asof, day, play, avoid,
                pattern_boost=pattern_boost,
                require_pattern=(args.mode == "pattern"),
            )
            top_secs = sector_scores.head(TOP_SECTORS)

            # 该板块最近的形态事件 → 分数桶 (用于等风险权重)
            sector_score_bucket: dict[str, int] = {}
            if pev is not None and args.position_sizing == "shape_risk":
                lut = vol_luts.get(day.year, {})
                recent_all = pev.filter(
                    (pl.col("breakout_date") <= day)
                    & (pl.col("breakout_date") >= day - timedelta(days=PATTERN_SIGNAL_TTL * 2)))
                # 同一板块可能有多个形态事件 → 取**最近突破日**的那个;
                # 同日则取分数最高的 (信息量最大)。
                best_by_sector: dict[str, tuple[date, float, int]] = {}
                for r in recent_all.iter_rows(named=True):
                    b = r.get("score_bucket")
                    if b is None:
                        continue
                    key = r["symbol"]
                    sc = float(r.get("shape_score") or 0.0)
                    bd = r["breakout_date"]
                    cur = best_by_sector.get(key)
                    if cur is None or (bd, sc) > (cur[0], cur[1]):
                        best_by_sector[key] = (bd, sc, int(b))
                for sym, (_bd, _sc, b) in best_by_sector.items():
                    sector_score_bucket[sym] = b

            # 每个板块选相对强度最好的成分股
            candidates = []
            for sr in top_secs.iter_rows(named=True):
                sec = sr["symbol"]
                # sorted: set 的迭代顺序不保证, 切片会让"每板块只扫前 60 只"
                # 的结果随运行变化 —— 排序保证可复现
                members = sorted(m for m in sector_members.get(sec, set())
                                 if m in stock_groups and m not in positions
                                 and m not in stock_avoid_now)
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
                scored.sort(key=lambda x: x[1], reverse=args.selection != "contrarian")
                for m, mom, px in scored[:TOP_STOCKS_PER_SECTOR]:
                    candidates.append((m, sec, sr["name"], mom))

            # ── 4. T+1 开盘买入 (下一交易日) ──
            if di + 1 < len(trading_days):
                next_day = trading_days[di + 1]
                slot = max(0, min(MAX_POSITIONS - len(positions),
                                  int((target_value - held_value) / (args.capital * 0.1))))
                slot = max(slot, 1 if candidates else 0)
                base_value = min(args.capital * 0.10,
                                 (target_value - held_value) / max(1, len(candidates)))
                # 等风险权重: 分数越高 → 预测波动越大 → 仓位越小
                weights = []
                for m, sec, sec_name, mom in candidates:
                    b = sector_score_bucket.get(sec)
                    if b is None:
                        w = 1.0
                    else:
                        w = risk_weight(b, vol_luts.get(day.year, {}))
                    weights.append(w)
                # 权重只在**实际要买的** slot 个候选之间重新分配, 总预算不变
                chosen = candidates[:slot]
                w_chosen = weights[:slot]
                wsum = sum(w_chosen) or 1.0
                budget = base_value * len(chosen)
                for (m, sec, sec_name, mom), w in zip(chosen, w_chosen):
                    per_value = budget * (w / wsum)
                    px = stock_open(m, next_day)
                    if not px or cash < per_value * (1 + FEE_BUY):
                        continue
                    spend = min(per_value, cash / (1 + FEE_BUY))
                    cash -= spend
                    positions[m] = Position(
                        symbol=m, name=name_map.get(m, m), sector=sec_name,
                        entry=px, entry_date=next_day,
                        shares_value=spend * (1 - FEE_BUY), stop=px * (1 + stop_loss))
                    held_value = sum(p.shares_value for p in positions.values())
                    if held_value >= target_value:
                        break

        # ── 净值 ──
        # 持仓按当日收盘盯市
        mv = 0.0
        for sym, pos in positions.items():
            g = stock_groups.get(sym)
            r = g.filter(pl.col("date") == day) if g is not None else None
            if r is not None and r.height > 0:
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
            if r is not None and r.height > 0:
                cash += pos.shares_value * (r["close"][0] / pos.entry) * (1 - FEE_SELL)
                trades.append({"symbol": sym, "name": pos.name, "sector": pos.sector,
                                "entry_date": pos.entry_date, "entry": pos.entry,
                                "exit_date": last_day, "exit": r["close"][0],
                                "reason": "期末", "ret": r["close"][0] / pos.entry - 1})
        positions.clear()
        nav_curve[-1]["nav"] = cash
        nav_curve[-1]["cash"] = cash

    # ── 绩效 ──
    # nav 归一化为「净值倍数」(期初 = 1.0), 后续所有指标都基于它
    nav = pl.DataFrame(nav_curve).with_columns(pl.col("nav") / args.capital)
    nav = nav.rename({"literal": "unit"}) if "literal" in nav.columns else nav
    rets = nav["nav"].pct_change().drop_nulls()
    total_ret = nav["nav"][-1] - 1.0          # 净值倍数 - 1 = 总收益率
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
    print(f"初始资金: {args.capital:,.0f}  期末净值: {nav['nav'][-1]:.4f} "
          f"(资产 {nav['nav'][-1] * args.capital:,.0f})")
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

    # 分年度稳健性 —— 防止总收益靠某一年的行情撑起来
    nav_y = nav.with_columns(pl.col("date").dt.year().alias("year"))
    yearly = []
    for key, g in nav_y.group_by("year", maintain_order=True):
        # ⚠️ polars 的 group_by 迭代键可能是**列表/元组** ([2022],), 不是标量
        year = key[0] if isinstance(key, (list, tuple)) else key
        g = g.sort("date")
        end_nav = g["nav"][-1]
        # 用上一年最后一个净值做基准, 避免漏掉跨年行情
        prev_rows = nav_y.filter(pl.col("year") < year)
        base = prev_rows.sort("date")["nav"][-1] if prev_rows.height else 1.0
        yr_ret = end_nav / base - 1
        peak = g["nav"].cum_max()
        ydd = (g["nav"] / peak - 1).min()
        yearly.append({"year": year, "ret": yr_ret, "maxdd": ydd,
                       "days": g.height, "nav_end": end_nav})
    ydf = pl.DataFrame(yearly)
    print("\n分年度:")
    for r in ydf.iter_rows(named=True):
        print(f"  {r['year']}  收益 {r['ret']:>+7.2%}  最大回撤 {r['maxdd']:>7.2%}  "
              f"{r['days']:>3} 日  年末净值 {r['nav_end']:.4f}")
    pos_years = (ydf["ret"] > 0).sum()
    print(f"  → {pos_years}/{ydf.height} 年为正")

    # 同期基准对比 —— 策略大量时间持有现金, 必须跟同期市场比
    bench = benchmark_stats(sectors, nav["date"][0], nav["date"][-1])
    if bench:
        print("\n同期基准 (全市场等权板块指数):")
        print(f"  总收益 {bench['total']:+.2%}  年化 {bench['ann']:+.2%}  "
              f"最大回撤 {bench['mdd']:.2%}  年化波动 {bench['vol']:.2%}  "
              f"夏普 {bench['sharpe']:.2f}")
        print(f"  本策略 vs 基准: 总收益 {total_ret - bench['total']:+.2%}  "
              f"最大回撤 {dd - bench['mdd']:+.2%}  "
              f"夏普 {sharpe - bench['sharpe']:+.2f}")

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / "e2e_nav.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    nav.write_parquet(out)
    if trades:
        pl.DataFrame(trades).write_parquet(out.parent / "e2e_trades.parquet")
    ydf.write_parquet(out.parent / f"{out.stem}_yearly.parquet")
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

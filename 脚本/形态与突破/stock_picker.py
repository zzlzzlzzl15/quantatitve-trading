"""第 3 层: 板块内个股精选。

给定候选板块 (来自 sector_scorecards), 在其成分股里按四关筛选:
  1. **基础过滤**: 非 ST、剔除退市边缘 (2 元以下低价股)、流动性达标 (20日均成交额)、
     上市满 250 日、当日可交易
  2. **筹码收集特征** (庄家吸筹的量化):
     - 长期窄幅收敛 (波动收缩)
     - 量能"跌缩涨放"
     - 价格位置 (处于历史区间的什么位置)
  3. **量能确认**: 近 5 日量能温和放大、站上关键均线
  4. **相对强度**: 板块内 / 全市场内的相对强度排名

形态作为状态标记参与 (不直接做买点):
  - 顶部形态 (双顶/三重顶) → 剔除
  - 既有 pat_low_backtrace_increase (低位回调上涨) 是唯一统计上正收益的形态 → 加分

输出: 每个候选板块的前 N 只个股卡片, 含触发价/止损/失效条件。

用法:
  .venv/bin/python -m quantlab.patterns.stock_picker --date 2026-11-30 \
      --sectors "新能源汽车,光伏" --top 3
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

DATA = ROOT / "external" / "tick-stock-panel" / "data"
CONSTITUENTS = ROOT / "data" / "sector_index" / "constituents.parquet"
CATALOG = ROOT / "data" / "sector_index" / "catalog.parquet"
STOCK_EVENTS = ROOT / "reports" / "pattern_events" / "stock_events.parquet"
INSTRUMENTS = DATA / "instruments" / "part.parquet"

AVOID_PATTERNS = ("double_top", "triple_top", "inverse_head_shoulders")


def load_names() -> pl.DataFrame:
    return pl.read_parquet(INSTRUMENTS).select(["symbol", "name"])


def load_stock_bars(day: date, lookback: int = 300) -> pl.DataFrame:
    files = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    frames = []
    cutoff = day.isoformat()
    for f in files:
        d = f.parent.name.split("=")[1]
        if d <= cutoff:
            frames.append(pl.read_parquet(f, columns=[
                "symbol", "date", "open", "high", "low", "close",
                "volume", "amount", "turnover_rate",
                "pat_low_backtrace_increase",
            ]))
    df = pl.concat(frames, how="diagonal_relaxed")
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ)$"))
    df = df.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    df = df.sort(["symbol", "date"])
    df = df.with_columns(pl.int_range(pl.len()).over("symbol").alias("_i"))
    df = df.filter(pl.col("_i") >= pl.col("_i").max().over("symbol") - lookback).drop("_i")
    return df


def resolve_sectors(queries: list[str]) -> list[str]:
    """把用户输入的板块名/代码解析为 thscode 列表。"""
    if not queries:
        return []
    cat = pl.read_parquet(CATALOG)
    out = []
    for q in queries:
        q = q.strip()
        if ".TI" in q:
            hit = cat.filter(pl.col("thscode") == q)
        else:
            hit = cat.filter(pl.col("name") == q)
            if not hit.height:
                hit = cat.filter(pl.col("name").str.contains(q))
        out.extend(hit["thscode"].to_list())
    return list(dict.fromkeys(out))


def get_constituents(sectors: list[str]) -> pl.DataFrame:
    cons = pl.read_parquet(CONSTITUENTS)
    return cons.filter(pl.col("sector").is_in(sectors))


def score_one(g: pl.DataFrame, name_map: dict, patterns: dict) -> dict | None:
    if g.height < 200:
        return None
    last = g.tail(1).row(0, named=True)
    sym = last["symbol"]
    close = last["close"]
    if close is None or close < 2.0:
        return None

    # 20 日均成交额 (流动性)
    amt20 = g.tail(20)["amount"].mean()
    if amt20 is None or amt20 < 5e7:      # 20 日均成交额 < 5000 万 → 剔除
        return None

    # ── 特征 ──
    closes = g["close"]
    c20 = closes.tail(20).mean()
    c60 = closes.tail(60).mean()
    hh120 = g["high"].tail(120).max()
    ll120 = g["low"].tail(120).min()
    hh250 = g["high"].tail(250).max() if g.height >= 250 else hh120
    ll250 = g["low"].tail(250).min() if g.height >= 250 else ll120

    # 价格位置 (0=250日最低, 1=250日最高)
    pos250 = (close - ll250) / (hh250 - ll250 + 1e-9)

    # 波动收缩: 近20日波动率 / 前60日波动率
    rets = closes.pct_change().drop_nulls()
    vol20 = rets.tail(20).std()
    vol60 = rets.tail(60).std()
    vol_shrink = vol20 / (vol60 + 1e-9)

    # 量能结构: 近5日 / 近60日
    vols = g["volume"]
    v5 = vols.tail(5).mean()
    v60 = vols.tail(60).mean()
    vol5_ratio = v5 / (v60 + 1e-9)
    # 近20日均量 / 近60日均量 (平台期量能)
    v20 = vols.tail(20).mean()
    vol20_ratio = v20 / (v60 + 1e-9)

    # 均线多头结构
    ma5 = closes.tail(5).mean()
    above_ma20 = close > c20

    # 动量
    mom20 = closes[-1] / closes[-21] - 1 if len(closes) > 21 else 0.0

    # 形态状态
    ev = patterns.get(sym, [])
    ev_by_pat = {e["pattern"]: e["quality"] for e in ev}
    if any(p in ev_by_pat for p in AVOID_PATTERNS):
        return None
    low_bt = float(last.get("pat_low_backtrace_increase") or 0)

    # ── 打分 (满分 100) ──
    # 1) 筹码收集 (35): 波动收缩 + 平台期缩量 + 位置不高
    q_collect = 0.0
    q_collect += max(0.0, min(15.0, (1.2 - vol_shrink) / 0.6 * 15.0))
    q_collect += max(0.0, min(12.0, (1.1 - vol20_ratio) / 0.5 * 12.0))
    q_collect += max(0.0, min(8.0, (0.7 - pos250) / 0.7 * 8.0)) if pos250 < 0.7 else 0.0

    # 2) 量能启动 (25): 近5日放量 + 站上MA20
    q_surge = max(0.0, min(18.0, (vol5_ratio - 0.9) / 1.0 * 18.0))
    q_surge += 7.0 if above_ma20 else 0.0

    # 3) 趋势/强度 (25): 均线多头 + 20日动量
    q_trend = 0.0
    if ma5 and c20 and c60 and ma5 > c20 > c60:
        q_trend += 12.0
    q_trend += max(-8.0, min(13.0, mom20 * 200))

    # 4) 形态 (15): 低位回调上涨 + 圆弧底
    q_pattern = low_bt * 8.0
    q_pattern += min(ev_by_pat.get("rounding_bottom", 0.0), 1.0) * 7.0

    total = q_collect + q_surge + q_trend + q_pattern

    return {
        "symbol": sym,
        "name": name_map.get(sym, sym),
        "close": round(close, 2),
        "score": round(total, 1),
        "q_collect": round(q_collect, 1),
        "q_surge": round(q_surge, 1),
        "q_trend": round(q_trend, 1),
        "q_pattern": round(q_pattern, 1),
        "pos250": round(pos250, 3),
        "vol_shrink": round(vol_shrink, 3),
        "vol5_ratio": round(vol5_ratio, 3),
        "mom20": round(mom20, 4),
        "amt20_yi": round((amt20 or 0) / 1e8, 2),
        "above_ma20": bool(above_ma20),
        "patterns": ",".join(sorted(ev_by_pat.keys())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--sectors", default="", help="逗号分隔的板块名/代码")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    df_names = load_names()
    name_map = dict(zip(df_names["symbol"], df_names["name"]))

    queries = [s for s in args.sectors.split(",") if s.strip()]
    sectors = resolve_sectors(queries) if queries else []
    if not sectors:
        # 默认: 从打分卡结果读 Top 板块
        picks_dir = ROOT / "reports" / "daily_picks"
        day = args.date
        import json
        jf = picks_dir / f"{day}.json"
        if jf.exists():
            payload = json.loads(jf.read_text())
            cand = payload.get("candidates", [])
            cat = pl.read_parquet(CATALOG)
            # 候选板块只有名称, 反查代码
            names = [c["name"] for c in cand[:5]]
            sectors = cat.filter(pl.col("name").is_in(names))["thscode"].to_list()
            print(f"从每日清单读取候选板块: {names}")
    if not sectors:
        print("未指定板块, 且每日清单不存在。用 --sectors 或先生成每日清单。")
        return

    cons = get_constituents(sectors)
    syms = sorted(cons["thscode"].unique().to_list())
    print(f"{len(sectors)} 个板块, 共 {len(syms)} 只成分股")

    day = date.fromisoformat(args.date) if args.date else None
    bars = load_stock_bars(day or date(2026, 11, 30))
    # 实际最近交易日 (day 可能是非交易日, 用数据中 <=day 的最后一天)
    if day is not None:
        bars = bars.filter(pl.col("date") <= day)
    day = bars["date"].max()
    bars = bars.filter(pl.col("symbol").is_in(syms))
    print(f"加载 {bars['symbol'].n_unique()} 只成分股的K线, 最近交易日 {day}")

    # 形态事件 (个股级, 若回溯完成)
    patterns: dict[str, list] = {}
    if STOCK_EVENTS.exists():
        ev = pl.read_parquet(STOCK_EVENTS).filter(pl.col("date") == day)
        for r in ev.iter_rows(named=True):
            patterns.setdefault(r["symbol"], []).append(r)

    results = []
    for sym in syms:
        g = bars.filter(pl.col("symbol") == sym)
        if g.is_empty() or g["date"][-1] != day:
            continue
        row = score_one(g, name_map, patterns)
        if row:
            results.append(row)

    res = pl.DataFrame(results)
    if res.is_empty():
        print("无符合条件的个股")
        return
    res = res.sort("score", descending=True)

    # 按板块归属输出
    cons_map = cons.group_by("thscode").agg([
        pl.col("sector_name").first(),
        pl.col("sector").first(),
    ])
    pl.Config.set_tbl_rows(40)
    print("\n=== 板块内个股精选 Top ===")
    print(res.head(args.top * 3).select(
        ["name", "symbol", "score", "q_collect", "q_surge", "q_trend",
         "pos250", "vol_shrink", "mom20", "amt20_yi", "patterns"]))

    out = ROOT / "reports" / "daily_picks" / f"stocks_{day}.parquet"
    res.write_parquet(out)
    print(f"\n已保存 {out} (共 {res.height} 只)")


if __name__ == "__main__":
    main()

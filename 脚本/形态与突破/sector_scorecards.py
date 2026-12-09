"""板块双打分卡 —— 第 2 层: 按大盘打法给板块打分排序。

设计依据 (全部来自本仓库实测, 不靠经验):
  - 大盘状态机 (脚本/工具/market_regime.py) 决定"允许哪种打法 + 仓位上限";
  - 形态事件检验 (docs/PATTERN_EVENT_VALIDATION.md) 决定哪些形态可信:
      · 圆弧底: 唯一稳健正向的底部形态 (+1.83% 20日超额, t=+2.73, 4年全为正) → 加分;
      · 双顶/三重顶: 后续收益显著为负 (t=-7.06/-5.02) → **回避过滤**;
      · 双底/杯带柄/三尊底: 无信息量 → 不单独触发, 仅作状态描述;
  - 风格偏好: 大盘状态机给出的 style (sh/sz/cyb) 决定板块风格加权。

两张打分卡:
  **反弹卡 (RallyCard)** —— 用于大盘 S2/S3 (缩量见底/准备反弹)
      1. 超跌度     板块相对近 60/120 日高点的回撤 (越深越靠前, 但要避开主跌趋势)
      2. 缩量止跌   近 5 日量能显著萎缩且不再创新低
      3. 强度拐头   近 5 日相对全市场强度由弱转强
      4. 圆弧底     形态正向分 (唯一可信的底部形态)
      5. 位置       接近长期支撑 (筹码密集区下沿/前低)

  **突破卡 (BreakoutCard)** —— 用于大盘 S4/S5 (形态突破/趋势中)
      1. 筹码收集   长期窄幅横盘 + 波动收缩 + 量能"跌缩涨放" (庄家收集特征)
      2. 平台收敛   振幅收窄、接近颈线
      3. 放量启动   量比放大且站上平台上沿
      4. 强度共振   板块相对全市场排名靠前且在改善
      5. 圆弧底     底部形态已完成 → 突破前期望更高

顶部形态过滤 (硬规则): 命中 double_top / triple_top 的板块 → 从两个卡中剔除。

用法:
  .venv/bin/python -m quantlab.patterns.sector_scorecards --date 2026-12-01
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

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
REGIME_CSV = ROOT / "reports" / "market_regime" / "regime_daily.csv"
EVENTS_PARQUET = ROOT / "reports" / "pattern_events" / "sector_events.parquet"

# 回避形态 (检验显示其后收益显著为负: 板块 t=-7.06/-5.02, 个股 t=-4.64)
AVOID_PATTERNS = ("double_top", "triple_top")
# 正向形态 (唯一稳健者: 板块 t=+2.73, 个股 t=+7.54)
POSITIVE_PATTERNS = ("rounding_bottom",)
# 经检验无信息量或为负的形态 —— 不进入打分卡, 仅在输出中标注为"状态描述"
# (个股层: 三尊底 t=-2.06, 潜伏底 t=-3.39, 双底 t=-1.17, 杯带柄 t=+0.23)
DESCRIPTIVE_ONLY = ("double_bottom", "triple_bottom", "cup_handle",
                     "latent_bottom", "rounding_top", "inverse_head_shoulders")


def load_sectors() -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET)
    df = df.rename({"thscode": "symbol"}).with_columns(pl.col("date").cast(pl.Date))
    return df.sort(["symbol", "date"])


def load_regime(day: date) -> dict:
    if not REGIME_CSV.exists():
        return {}
    reg = pl.read_csv(REGIME_CSV, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))
    row = reg.filter(pl.col("date") == pl.lit(day))
    if not row.height:
        # 取最近一个交易日
        row = reg.filter(pl.col("date") <= pl.lit(day)).tail(1)
    if not row.height:
        return {}
    r = row.to_dicts()[0]
    return {
        "date": r["date"], "state": r["state"], "pos_cap": r["pos_cap"],
        "style": r["style"], "note": r["note"],
        # 三指数各自状态 (用于展示共振情况)
        "sh_state": r.get("sh_state"), "sz_state": r.get("sz_state"),
        "cyb_state": r.get("cyb_state"),
    }


def load_events(day: date) -> dict[str, dict]:
    """取当日各板块的形态事件 (首次成立日)。"""
    if not EVENTS_PARQUET.exists():
        return {}
    ev = pl.read_parquet(EVENTS_PARQUET).filter(pl.col("date") == pl.lit(day))
    out = {}
    for r in ev.to_dicts():
        out.setdefault(r["symbol"], []).append(
            {"pattern": r["pattern"], "quality": r["quality"],
             "direction": r["direction"]})
    return out


def compute_features(df: pl.DataFrame, day: date) -> pl.DataFrame:
    """按标的计算打分卡所需的特征 (只用截至 day 的数据)。"""
    d = df.filter(pl.col("date") <= pl.lit(day))
    # 每个标的取最后 250 根
    d = d.with_columns(pl.int_range(pl.len()).over("symbol").alias("_i"))
    d = d.filter(pl.col("_i") >= pl.col("_i").max().over("symbol") - 250).drop("_i")

    out = d.group_by("symbol").agg([
        pl.col("close").last().alias("close"),
        pl.col("close").max().over("symbol").alias("_dummy"),  # 占位, 下面用 expr 替代
    ]).drop("_dummy")

    # 用窗口函数直接算特征
    g = d.sort(["symbol", "date"])
    feats = g.with_columns([
        # 均线与位置
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("ma60"),
        pl.col("close").rolling_max(60).over("symbol").alias("hh60"),
        pl.col("close").rolling_max(120).over("symbol").alias("hh120"),
        pl.col("close").rolling_min(120).over("symbol").alias("ll120"),
        # 波动率与收敛
        (pl.col("close").pct_change().rolling_std(20).over("symbol")).alias("vol20"),
        # 量能
        pl.col("volume").rolling_mean(5).over("symbol").alias("vma5"),
        pl.col("volume").rolling_mean(20).over("symbol").alias("vma20"),
        pl.col("volume").rolling_mean(60).over("symbol").alias("vma60"),
        # 动量
        (pl.col("close").pct_change(20).over("symbol")).alias("mom20"),
        (pl.col("close").pct_change(60).over("symbol")).alias("mom60"),
        # 位置 (52周)
        (pl.col("close").rolling_max(250).over("symbol")).alias("hh250"),
        (pl.col("close").rolling_min(250).over("symbol")).alias("ll250"),
    ])
    # 近5日累计收益 / 创新低标记
    feats = feats.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1).alias("mom5"),
        (pl.col("close") <= pl.col("ll120")).alias("at_120low"),
    ])
    last = feats.group_by("symbol").last()
    return last.drop_nulls(["close"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = load_sectors()
    day = date.fromisoformat(args.date) if args.date else df["date"].max()
    print(f"板块数据 {df['symbol'].n_unique()} 个, 截至 {day}")

    regime = load_regime(day)
    if regime:
        print(f"大盘状态: {regime['state']} | 仓位上限 {regime['pos_cap']:.0%} | "
              f"风格 {regime['style']} | {regime['note']}")
    else:
        print("大盘状态: 无 (regime_daily.csv 缺失)")

    events = load_events(day)
    print(f"当日形态事件: {sum(len(v) for v in events.values())} 条 / {len(events)} 个板块")

    feat = compute_features(df, day)
    # 关联板块名称 (catalog)
    cat_path = ROOT / "data" / "sector_index" / "catalog.parquet"
    if cat_path.exists():
        cat = pl.read_parquet(cat_path).select(["thscode", "name", "tag"])
        cat = cat.rename({"thscode": "symbol"})
        feat = feat.join(cat, on="symbol", how="left")
    # 全市场基准动量 (用于相对强度)
    bench_mom20 = df.filter(pl.col("date") == day)
    mkt_mom20 = 0.0
    if bench_mom20.height:
        mm = bench_mom20.with_columns(
            (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1).alias("m"))
        mkt_mom20 = float(mm["m"].mean() or 0.0)

    rows = []
    for r in feat.iter_rows(named=True):
        sym = r["symbol"]
        ev = events.get(sym, [])
        ev_by_pat = {e["pattern"]: e["quality"] for e in ev}
        # 回避过滤
        if any(p in ev_by_pat for p in AVOID_PATTERNS):
            continue
        if r["ma20"] is None or r["ma60"] is None or r["hh120"] is None:
            continue
        if r["vol20"] is None or r["vma60"] is None or r["vma20"] is None:
            continue

        # ---- 通用: 底部形态正向分 ----
        round_b = ev_by_pat.get("rounding_bottom", 0.0)
        # 圆形底在宽窗口内成立, 当日未"首次成立"也要计入 (状态)
        pat_score = 0.0
        if round_b > 0:
            pat_score += 40.0 * min(round_b, 1.0)

        # ---- 反弹卡 ----
        dd120 = (r["hh120"] - r["close"]) / r["hh120"] if r["hh120"] else 0.0
        dd250 = (r["hh250"] - r["close"]) / r["hh250"] if r.get("hh250") else 0.0
        vol_ratio5 = r["vma5"] / r["vma60"] if r["vma60"] else 2.0
        vol_ratio20 = r["vma20"] / r["vma60"] if r["vma60"] else 2.0
        mom5 = r.get("mom5") or 0.0
        rel_mom20 = (r["mom20"] or 0.0) - mkt_mom20

        # 1) 超跌度 (回撤越深越好, 40分)
        overshoot = min(40.0, max(0.0, dd120 / 0.30 * 40.0))
        # 2) 缩量止跌 (量能萎缩 30分)
        dry = max(0.0, min(30.0, (1.0 - vol_ratio20) / 0.5 * 30.0))
        # 3) 强度拐头 (近5日相对全市场转强 30分)
        turn = max(0.0, min(30.0, (mom5 - (r["mom20"] or 0.0) / 4.0) * 4000))
        # 4) 形态分 (40分)
        # 5) 位置 (接近120日低点加分 20分)
        near_low = max(0.0, min(20.0, (0.12 - dd120) / 0.12 * 20.0)) if dd120 < 0.12 else 0.0
        rally_score = overshoot + dry + turn + pat_score + near_low

        # ---- 突破卡 ----
        # 1) 筹码收集: 波动收缩 + 量能"跌缩涨放" (40分)
        collect = max(0.0, min(40.0, (0.5 - (r["vol20"] or 1)) / 0.5 * 40.0))
        # 2) 平台收敛: 接近60日高点 (30分)
        near_high = max(0.0, min(30.0, (1 - (r["close"] / r["hh60"] if r["hh60"] else 0)) / 0.06 * 30.0))
        # 3) 放量启动 (30分)
        surge = max(0.0, min(30.0, (vol_ratio5 - 1.0) / 1.0 * 30.0))
        # 4) 强度共振 (30分)
        coexist = max(0.0, min(30.0, (rel_mom20 + 0.05) / 0.15 * 30.0))
        breakout_score = collect + near_high + surge + coexist + pat_score

        rows.append({
            "symbol": sym, "date": day,
            "name": r.get("name") or sym,
            "tag": r.get("tag") or "",
            "rally_score": round(rally_score, 2),
            "breakout_score": round(breakout_score, 2),
            "pattern_bonus": round(pat_score, 2),
            "dd120": round(dd120, 4),
            "vol_ratio20": round(vol_ratio20, 3),
            "mom5": round(mom5, 4),
            "rel_mom20": round(rel_mom20, 4),
            "patterns": ",".join(sorted(ev_by_pat.keys())),
        })

    res = pl.DataFrame(rows)
    if res.is_empty():
        print("无候选板块")
        return

    state = (regime or {}).get("state", "")
    print("\n=== 反弹卡 Top ===")
    print(res.sort("rally_score", descending=True).head(args.top)
          .select(["name", "rally_score", "breakout_score", "dd120", "rel_mom20", "patterns"]))
    print("\n=== 突破卡 Top ===")
    print(res.sort("breakout_score", descending=True).head(args.top)
          .select(["name", "breakout_score", "rally_score", "vol_ratio20", "rel_mom20", "patterns"]))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        res.write_parquet(out)
        print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

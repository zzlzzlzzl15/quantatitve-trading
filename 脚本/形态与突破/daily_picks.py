"""每日操作清单 —— 三层框架的最终交付物。

输出结构 (Markdown + JSON):
  1. **大盘状态**: 三指数各自状态 + 聚合状态 + 仓位上限 + 风格偏好 + 依据
  2. **打法开关**: 当前允许哪种打法 (反弹/突破/防守), 依据大盘状态
  3. **候选板块**: 对应打法的打分卡 Top N (含形态状态、关键指标、触发理由)
  4. **回避提示**: 命中顶部形态 (双顶/三重顶) 的板块 → 明确提示"不碰"
  5. **个股候选**: 板块内按同一逻辑挑 1~3 只 (待接入 P6-3 个股级形态与筹码结构)

时点纪律: 全部使用截至 T 日收盘的数据; 建议按 **T+1 开盘** 执行。

用法:
  .venv/bin/python -m quantlab.patterns.daily_picks --date 2026-11-30
  .venv/bin/python -m quantlab.patterns.daily_picks --date 2026-11-30 --top 8 --stocks 3
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.sector_scorecards import (  # noqa: E402
    AVOID_PATTERNS, DESCRIPTIVE_ONLY, EVENTS_PARQUET, POSITIVE_PATTERNS,
    REGIME_CSV, SECTOR_PARQUET,
    compute_features, load_events, load_regime, load_sectors,
)

# 大盘状态 → (打法, 仓位说明)
PLAYBOOK = {
    "S1_下跌中": ("防守", "空仓或极轻仓试错；不新开突破仓"),
    "S2_缩量见底": ("反弹", "小仓位试错做超跌反弹，30% 以内"),
    "S3_准备反弹": ("反弹+埋伏", "主战阶段：反弹为主，可提前埋伏待突破板块"),
    "S4_形态突破": ("突破", "三指数全票突破，可做板块突破，但不追突破当日"),
    "S5_趋势中": ("持股", "顺势持有，逢高减仓（实测趋势中买入性价比最差）"),
    "S6a_顶部预警": ("减仓", "顶部迹象，只卖不买"),
    "S6_见顶趋势结束": ("清仓", "见顶确认，空仓观望"),
}


def fmt_pct(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x * 100:+.{digits}f}%"


def build_report(day: date, top: int, stocks: int) -> tuple[str, dict]:
    df = load_sectors()
    regime = load_regime(day)
    events = load_events(day)

    feat = compute_features(df, day)
    cat_path = ROOT / "data" / "sector_index" / "catalog.parquet"
    if cat_path.exists():
        cat = pl.read_parquet(cat_path).select(["thscode", "name", "tag"]).rename(
            {"thscode": "symbol"})
        feat = feat.join(cat, on="symbol", how="left")

    # 基准动量
    mkt_mom20 = 0.0
    bm = df.filter(pl.col("date") == day)
    if bm.height:
        mm = bm.with_columns(
            (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1).alias("m"))
        mkt_mom20 = float(mm["m"].mean() or 0.0)

    rows = []
    for r in feat.iter_rows(named=True):
        sym = r["symbol"]
        ev = events.get(sym, [])
        ev_by_pat = {e["pattern"]: e["quality"] for e in ev}
        avoid = [p for p in AVOID_PATTERNS if p in ev_by_pat]
        if avoid:
            continue
        if r["ma20"] is None or r["ma60"] is None or r["hh120"] is None:
            continue
        if r["vol20"] is None or r["vma60"] is None or r["vma20"] is None:
            continue

        dd120 = (r["hh120"] - r["close"]) / r["hh120"] if r["hh120"] else 0.0
        vol_ratio20 = r["vma20"] / r["vma60"] if r["vma60"] else 2.0
        mom5 = r.get("mom5") or 0.0
        rel_mom20 = (r["mom20"] or 0.0) - mkt_mom20
        pat_score = 40.0 * min(ev_by_pat.get("rounding_bottom", 0.0), 1.0)

        overshoot = min(40.0, max(0.0, dd120 / 0.30 * 40.0))
        dry = max(0.0, min(30.0, (1.0 - vol_ratio20) / 0.5 * 30.0))
        turn = max(0.0, min(30.0, (mom5 - (r["mom20"] or 0.0) / 4.0) * 4000))
        near_low = max(0.0, min(20.0, (0.12 - dd120) / 0.12 * 20.0)) if dd120 < 0.12 else 0.0
        rally = overshoot + dry + turn + pat_score + near_low

        collect = max(0.0, min(40.0, (0.5 - (r["vol20"] or 1)) / 0.5 * 40.0))
        near_high = max(0.0, min(30.0, (1 - (r["close"] / r["hh60"] if r["hh60"] else 0)) / 0.06 * 30.0))
        surge = max(0.0, min(30.0, (vol_ratio5_ratio(r, vol_ratio20) - 1.0) / 1.0 * 30.0))
        coexist = max(0.0, min(30.0, (rel_mom20 + 0.05) / 0.15 * 30.0))
        breakout = collect + near_high + surge + coexist + pat_score

        rows.append({
            "symbol": sym, "name": r.get("name") or sym, "tag": r.get("tag") or "",
            "rally_score": round(rally, 2), "breakout_score": round(breakout, 2),
            "pattern_score": round(pat_score, 1),
            "dd120": round(dd120, 4), "vol_ratio20": round(vol_ratio20, 3),
            "rel_mom20": round(rel_mom20, 4), "mom5": round(mom5, 4),
            "patterns": ",".join(sorted(k for k in ev_by_pat if k in POSITIVE_PATTERNS)),
            "descriptive": ",".join(sorted(k for k in ev_by_pat if k in DESCRIPTIVE_ONLY)),
        })

    res = pl.DataFrame(rows)
    state = regime.get("state", "")
    play, play_note = PLAYBOOK.get(state, ("观望", "状态未知, 建议观望"))

    # 回避板块
    avoid_rows = []
    for sym, ev in events.items():
        for e in ev:
            if e["pattern"] in AVOID_PATTERNS:
                avoid_rows.append({"symbol": sym, "pattern": e["pattern"],
                                   "quality": e["quality"]})
    avoid_df = pl.DataFrame(avoid_rows) if avoid_rows else pl.DataFrame(
        schema={"symbol": pl.Utf8, "pattern": pl.Utf8, "quality": pl.Float64})
    if not avoid_df.is_empty() and cat_path.exists():
        avoid_df = avoid_df.join(cat.select(["symbol", "name"]), on="symbol", how="left")

    # 按打法选卡
    if play in ("反弹", "反弹+埋伏"):
        card, card_name = "rally_score", "反弹卡"
    elif play in ("突破", "持股"):
        card, card_name = "breakout_score", "突破卡"
    else:
        card, card_name = "rally_score", "反弹卡(防守期仅参考)"

    cand = res.sort(card, descending=True).head(top) if not res.is_empty() else res

    # ── Markdown ──
    md = []
    md.append(f"# 每日操作清单 · {day}\n")
    md.append("> 数据截至收盘, 建议 **T+1 开盘**执行。仓位与打法由大盘周期自动决定。\n")

    md.append("## 一、大盘周期\n")
    if regime:
        md.append(f"| 项目 | 结论 |")
        md.append(f"|---|---|")
        md.append(f"| **聚合状态** | **{regime['state']}** |")
        md.append(f"| 仓位上限 | **{regime['pos_cap']:.0%}** |")
        md.append(f"| 风格偏好 | {regime.get('style', '—')} (最强指数) |")
        md.append(f"| 判定依据 | {regime.get('note', '')} |")
        md.append(f"| **当前打法** | **{play}** — {play_note} |")
        md.append("")
        md.append("三指数各自状态:")
        md.append("")
        md.append("| 指数 | 状态 |")
        md.append("|---|---|")
        for tag, label in (("sh", "上证指数"), ("sz", "深证成指"), ("cyb", "创业板指")):
            st = regime.get(f"{tag}_state")
            if st:
                md.append(f"| {label} | {st} |")
        md.append("")
    else:
        md.append("_大盘状态数据缺失 (regime_daily.csv)_\n")

    md.append(f"## 二、候选板块 ({card_name})\n")
    if not cand.is_empty():
        md.append(f"| # | 板块 | 分数 | 回撤120日 | 量能比 | 相对强度20日 | 已验证形态 | 仅状态描述 |")
        md.append("|---:|---|---:|---:|---:|---:|---|---|")
        for i, r in enumerate(cand.iter_rows(named=True), 1):
            md.append(f"| {i} | {r['name']} | {r[card]:.1f} | {fmt_pct(r['dd120'])} | "
                      f"{r['vol_ratio20']:.2f} | {fmt_pct(r['rel_mom20'])} | "
                      f"{r['patterns'] or '—'} | {r.get('descriptive') or '—'} |")
        md.append("")
        md.append("**形态说明**: `rounding_bottom` = 圆弧底 (唯一经检验稳健的正向形态, "
                  "20日超额 +1.83%, t=+2.73); 其余教科书形态经检验无信息量, "
                  "仅作状态描述, **不得单独作为买点**。\n")
    else:
        md.append("_无候选板块_\n")

    md.append("## 三、回避提示 (命中顶部形态, 不新开仓)\n")
    if not avoid_df.is_empty():
        md.append("| 板块 | 形态 | 质量分 |")
        md.append("|---|---|---:|")
        for r in avoid_df.sort("quality", descending=True).head(top * 2).iter_rows(named=True):
            md.append(f"| {r.get('name') or r['symbol']} | {r['pattern']} | {r['quality']:.2f} |")
        md.append("")
        md.append("> 双顶/三重顶之后板块 20 日超额显著为负 (t=-7.06/-5.02), "
                  "属于**回避信号**而非买点。\n")
    else:
        md.append("_当日无板块命中顶部形态_\n")

    md.append("## 四、执行纪律\n")
    md.append("1. **仓位**按上表上限执行, 不足则留现金, 不加杠杆。")
    md.append("2. 板块内个股需另过三关: ① 非ST/流动性达标 ② 筹码结构合理 "
              "(levels.py 筹码分布) ③ 量能与相对强度靠前。")
    md.append("3. 突破类个股必须带止损 (跌回平台/突破K线低点), 反弹类快进快出。")
    md.append("4. 大盘状态转 S5→S6 时, **减仓提示优先于任何新开仓信号**。")
    md.append("5. 所有信号 T 日收盘生成, **T+1 开盘执行**, 不追当日涨停。\n")

    payload = {
        "date": str(day),
        "regime": regime,
        "playbook": {"play": play, "note": play_note},
        "card": card_name,
        "candidates": cand.to_dicts() if not cand.is_empty() else [],
        "avoid": avoid_df.to_dicts() if not avoid_df.is_empty() else [],
        "market_mom20": round(mkt_mom20, 4),
    }
    return "\n".join(md), payload


def vol_ratio5_ratio(r: dict, fallback: float) -> float:
    """近5日量能 / 近60日量能 (突破卡的放量启动项)。"""
    v5 = r.get("vma5")
    v60 = r.get("vma60")
    if v5 is None or v60 is None or v60 <= 0:
        return fallback
    return v5 / v60


def _json_default(o):
    """JSON 兜底: date/datetime → ISO 字符串。"""
    if isinstance(o, (date,)):
        return o.isoformat()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--stocks", type=int, default=3)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    df = load_sectors()
    day = date.fromisoformat(args.date) if args.date else df["date"].max()
    md, payload = build_report(day, args.top, args.stocks)

    outdir = Path(args.outdir) if args.outdir else (
        ROOT / "reports" / "daily_picks")
    outdir.mkdir(parents=True, exist_ok=True)
    md_path = outdir / f"{day}.md"
    json_path = outdir / f"{day}.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8")
    print(md)
    print(f"\n已保存:\n  {md_path}\n  {json_path}")


if __name__ == "__main__":
    main()

"""把形态扫描结果导出为 TSP 扩展数据表 (ext-data), 供面板页面直接消费。

产物:
  TSP data/ext_data/ext_pattern_scan/config.json   # ext-data 配置 (snapshot 模式)
  TSP data/ext_data/ext_pattern_scan/part.parquet  # 行数据

字段:
  symbol/name/code  板块 (或个股) 代码与名称
  形态/级别/方向     中文形态名 / minor|major|grand / 买入候选|回避
  突破日/形成日      颈线突破日 (买点) 与形态几何形成日
  颈线/突破价/形态高度/量度目标/量比   形态几何与执行参数
  放量确认/成分股数   突破是否放量 / 板块成分股数量

用法:
  .venv/bin/python scripts/patterns/export_to_tsp_extdata.py --scope sector
  .venv/bin/python scripts/patterns/export_to_tsp_extdata.py --scope stock
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

TSP_DATA = ROOT / "external" / "tick-stock-panel" / "data"
EXT_DIR = TSP_DATA / "ext_data" / "ext_pattern_scan"

PATTERN_CN = {
    "double_bottom": "双底", "double_top": "双顶",
    "head_shoulder_bottom": "头肩底",
    "inverse_head_shoulders": "倒头肩(反马鞍)",
    "triple_bottom": "三尊底", "triple_top": "三重顶",
    "cup_handle": "杯状带柄",
}
DIRECTION_CN = {"bottom": "买入候选", "top": "回避"}

FIELDS = [
    ("symbol", "string", "代码"),
    ("name", "string", "名称"),
    ("code", "string", "纯代码"),
    ("形态", "string", "形态"),
    ("级别", "string", "级别"),
    ("方向", "string", "方向"),
    ("突破日", "string", "突破日"),
    ("形成日", "string", "形成日"),
    ("颈线", "float64", "颈线"),
    ("突破价", "float64", "突破价"),
    ("形态高度", "float64", "形态高度"),
    ("量度目标", "float64", "量度目标"),
    ("量比", "float64", "量比"),
    ("放量确认", "boolean", "放量确认"),
    ("形态分数", "float64", "形态分数"),
    ("风险权重", "float64", "风险权重"),
    ("成分股数", "int64", "成分股数"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="sector", choices=["sector", "stock"])
    ap.add_argument("--days", type=int, default=30, help="导出最近 N 天的突破事件")
    ap.add_argument("--out-dir", default=str(EXT_DIR))
    args = ap.parse_args()

    ev_path = ROOT / "reports" / "pattern_events" / f"{args.scope}_breakouts.parquet"
    if not ev_path.exists():
        raise SystemExit(f"突破事件不存在: {ev_path}\n请先运行 backtest_breakouts")

    ev = pl.read_parquet(ev_path)
    for c in ("formed_date", "breakout_date"):
        if c in ev.columns and ev.schema.get(c) != pl.Date:
            ev = ev.with_columns(pl.col(c).cast(pl.Date))

    # ── 形态分数 (连续 0~100) 与等风险权重 ──
    # ⚠️ 横截面分位必须在**全部**事件上算, 不能只在导出的最近 N 天里算,
    #    否则"分数"变成"最近 30 天里的相对排名", 失去跨期可比性。
    from scripts.patterns.shape_score import add_shape_scores
    ev = add_shape_scores(ev)
    # 风险权重: 分数高 → 预测波动大 → 仓位小 (分数→波动率的映射见 shape_score.py)
    ev = ev.with_columns(
        (1.0 / pl.col("shape_score").clip(20.0, 90.0) * 55.0).alias("风险权重"))

    if args.scope == "sector":
        cat = pl.read_parquet(ROOT / "data" / "sector_index" / "catalog.parquet").rename(
            {"thscode": "symbol"})
        name_map = dict(zip(cat["symbol"], cat["name"]))
        cons = pl.read_parquet(ROOT / "data" / "sector_index" / "constituents.parquet")
        member_count = {
            r["sector"]: r["n"] for r in
            cons.group_by("sector").agg(pl.len().alias("n")).iter_rows(named=True)
        }
    else:
        inst = pl.read_parquet(TSP_DATA / "instruments" / "part.parquet").select(
            ["symbol", "name"])
        name_map = dict(zip(inst["symbol"], inst["name"]))
        member_count = {}

    code_map = {s: s.split(".")[0] for s in name_map}

    latest = ev["breakout_date"].max()
    ev = ev.filter(pl.col("breakout_date") >= latest - timedelta(days=args.days))

    df = ev.with_columns([
        pl.col("symbol").replace_strict(name_map, default="").alias("name"),
        pl.col("symbol").replace_strict(code_map, default="").alias("code"),
        pl.col("pattern").replace_strict(PATTERN_CN, default=pl.col("pattern")).alias("形态"),
        pl.col("direction").replace_strict(DIRECTION_CN, default="").alias("方向"),
        pl.col("scale").alias("级别"),
        pl.col("breakout_date").cast(pl.Utf8).alias("突破日"),
        pl.col("formed_date").cast(pl.Utf8).alias("形成日"),
        pl.col("neckline").round(3).alias("颈线"),
        pl.col("breakout_price").round(3).alias("突破价"),
        pl.col("height_pct").round(4).alias("形态高度"),
        pl.col("target").round(3).alias("量度目标"),
        pl.col("volume_ratio").round(3).alias("量比"),
        pl.col("volume_confirmed").alias("放量确认"),
        pl.col("shape_score").round(1).alias("形态分数"),
        pl.col("风险权重").round(3).alias("风险权重"),
    ])
    df = df.with_columns(
        pl.col("symbol").replace_strict(member_count, default=0).alias("成分股数"))
    df = df.select([f[0] for f in FIELDS]).sort(
        ["突破日", "形态分数"], descending=[True, True])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_dir / "part.parquet")

    config = {
        "id": "ext_pattern_scan",
        "label": "形态扫描(颈线放量突破)",
        "mode": "snapshot",
        "fields": [{"name": n, "dtype": d, "label": l} for n, d, l in FIELDS],
        "description": (
            "日本蜡烛图经典形态的颈线放量突破扫描结果。买入候选=底部形态放量突破颈线"
            "(5-10日短线); 回避=顶部形态放量跌破颈线。"
            "形态分数=四个形态几何特征的当日横截面分位均值(0~100), "
            "该分数稳定预测后续波动率(不预测方向), 用于等风险仓位。"
            "判据与检验见 docs/PATTERN_V2_BREAKOUT_VALIDATION.md, "
            "分数口径见 docs/SHAPE_SCORE_POSITION_SIZING.md"),
        "symbol_map": {"type": "mapped", "col": "symbol"},
        "code_map": {"type": "computed", "from": "symbol", "method": "strip_exchange"},
        "market_level": False,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    n_buy = df.filter(pl.col("方向") == "买入候选").height
    n_avoid = df.filter(pl.col("方向") == "回避").height
    print(f"导出 {df.height} 行 → {out_dir}")
    print(f"  买入候选 {n_buy} 条, 回避 {n_avoid} 条")
    print(f"  放量确认比例 {df['放量确认'].mean():.1%}")
    print(f"  最新突破日 {df['突破日'].max()}")
    print("\n样例:")
    print(df.head(6).select(
        ["name", "形态", "级别", "方向", "突破日", "颈线", "量比", "形态分数"]))


if __name__ == "__main__":
    main()

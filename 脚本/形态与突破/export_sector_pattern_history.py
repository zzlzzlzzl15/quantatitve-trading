"""把板块形态突破事件导出为 TSP ext-data 表 (历史全量 + 统计)。

## 与 export_to_tsp_extdata.py 的区别

`export_to_tsp_extdata.py` 导出的是**最新一次扫描的快照** (snapshot 模式,
616 行) —— 只能看"当前有哪些板块在形态突破"。

本脚本导出**历史全量事件** (2021-12-06 ~ 2026-12-03, 约 2 万+ 行) ——
可以按形态/级别/日期筛选, 看每种形态在历史上的表现。

## 输出两张表

1. `ext_sector_pattern_history` (table 模式)
   历史事件明细, 每行一个 (板块, 形态, 级别, 突破日)。
   列: 板块代码/名称/分类/形态/级别/方向/形成日/突破日/等待天数/
       颈线/突破价/形态高度/量度目标/量比/放量确认/形态分数/可信度分项/
       前瞻收益 (5/10/20/40 日)

2. `ext_sector_pattern_stats` (table 模式)
   按 (形态, 级别) 聚合的统计 —— 事件数、胜率、平均收益、t 值、逐年稳定性。

## 前瞻收益口径

`fwd_H = close.shift(-(H+1)) / open.shift(-1) * (1 - FEE) - 1`
即 T+1 开盘买入、T+H+1 收盘卖出, 扣双边成本。**这是事后标签**,
只用于统计展示, 不参与形态识别 (识别只用突破前的几何)。

⚠️ 前瞻收益是**未来数据** —— 页面上必须标注, 它是"这个形态历史上
表现如何", 不是"明天会怎样"。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
EVENTS = ROOT / "reports" / "pattern_events" / "sector_breakouts_v2.parquet"
SECTOR_DAILY = ROOT / "data" / "sector_index" / "daily.parquet"
OUT_DIR = ROOT / "external" / "tick-stock-panel" / "data" / "ext_data"

FEE = 0.0011 + 0.002
HORIZONS = (5, 10, 20, 40)

# 形态中文名 (与 detectors/base.py NAMES 一致)
PATTERN_CN = {
    "double_bottom": "双底", "double_top": "双顶",
    "triple_bottom": "三尊底", "triple_top": "三重顶",
    "head_shoulder_bottom": "头肩底", "inverse_head_shoulders": "倒头肩",
    "cup_handle": "杯状带柄",
    "rounding_bottom": "圆弧底", "rounding_top": "圆弧顶",
    "latent_bottom": "潜伏底",
    "v_reversal": "V形反转", "inverted_v_reversal": "倒V形反转",
    "ascending_triangle": "上升三角形", "descending_triangle": "下降三角形",
    "rising_wedge": "上升楔形", "falling_wedge": "下降楔形",
}
SCALE_CN = {"minor": "小形态", "major": "中形态", "grand": "大形态"}
DIR_CN = {"bottom": "底部(做多候选)", "top": "顶部(回避/做空)"}


def load_events() -> pl.DataFrame:
    if not EVENTS.exists():
        raise SystemExit(f"事件表不存在: {EVENTS}\n先跑 backtest_breakouts.py")
    return pl.read_parquet(EVENTS)


def add_forward_returns(events: pl.DataFrame) -> pl.DataFrame:
    """给事件加前瞻收益 (事后标签, 仅用于统计展示)。"""
    daily = pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"})
    daily = daily.sort(["symbol", "date"])
    exprs = []
    for h in HORIZONS:
        exprs.append(
            (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1)
            .alias(f"fwd_{h}")
        )
    daily = daily.with_columns(exprs)
    cols = ["symbol", "date", *[f"fwd_{h}" for h in HORIZONS]]
    # 左表只有 breakout_date 没有 date → join 后右表的 date 会变成 date_right,
    # 直接 drop("date") 会报 ColumnNotFoundError。这里用 select 精确取列。
    return events.join(
        daily.select(cols),
        left_on=["symbol", "breakout_date"],
        right_on=["symbol", "date"],
        how="left",
    ).select(events.columns + [f"fwd_{h}" for h in HORIZONS])


def build_history_table(events: pl.DataFrame) -> pl.DataFrame:
    """历史事件明细表。"""
    meta = pl.read_parquet(SECTOR_DAILY, columns=["thscode", "name", "tag"]).unique(subset=["thscode"])
    df = events.join(meta, left_on="symbol", right_on="thscode", how="left")

    out = df.with_columns(
        pl.col("symbol").alias("板块代码"),
        pl.col("name").alias("板块名称"),
        pl.col("tag").replace({"cn_concept": "概念", "industry": "行业"}).alias("分类"),
        pl.col("pattern").replace(PATTERN_CN).alias("形态"),
        pl.col("scale").replace(SCALE_CN).alias("级别"),
        pl.col("direction").replace(DIR_CN).alias("方向"),
        pl.col("formed_date").alias("形成日"),
        pl.col("breakout_date").alias("突破日"),
        pl.col("wait_days").alias("等待天数"),
        pl.col("neckline").round(3).alias("颈线"),
        pl.col("breakout_price").round(3).alias("突破价"),
        pl.col("height_pct").round(4).alias("形态高度占比"),
        pl.col("target").round(3).alias("量度目标"),
        pl.col("volume_ratio").round(2).alias("量比"),
        pl.col("volume_confirmed").alias("放量确认"),
        pl.col("formed_quality").round(4).alias("形态分数"),
        # 形态构成点 (K 线图标注用): JSON 字符串, 每项 {date, price, role}
        pl.col("points").alias("构成点"),
        # 颈线斜率 (每根 K 线的价格变动绝对值; 水平形态为 0)
        pl.col("neckline_slope").alias("颈线斜率"),
    )
    for h in HORIZONS:
        out = out.with_columns(
            (pl.col(f"fwd_{h}") * 100).round(2).alias(f"前瞻{h}日收益%")
        )
    keep = [
        "板块代码", "板块名称", "分类", "形态", "级别", "方向",
        "形成日", "突破日", "等待天数", "颈线", "突破价", "形态高度占比",
        "量度目标", "量比", "放量确认", "形态分数", "构成点", "颈线斜率",
        *[f"前瞻{h}日收益%" for h in HORIZONS],
    ]
    return out.select(keep).sort(["突破日", "板块代码"])


def build_stats_table(events: pl.DataFrame) -> pl.DataFrame:
    """按 (形态, 级别) 聚合的统计表。"""
    df = events.with_columns(
        pl.col("breakout_date").cast(pl.Utf8).str.slice(0, 4).alias("year")
    )
    rows = []
    for (pattern, scale, direction), g in df.group_by(["pattern", "scale", "direction"]):
        row = {
            "形态": PATTERN_CN.get(pattern, pattern),
            "级别": SCALE_CN.get(scale, scale),
            "方向": DIR_CN.get(direction or "", direction or ""),
            "事件数": g.height,
        }
        for h in HORIZONS:
            vals = g[f"fwd_{h}"].drop_nulls()
            if len(vals) < 10:
                row[f"{h}日胜率%"] = None
                row[f"{h}日平均收益%"] = None
                row[f"{h}日t值"] = None
                continue
            m, sd = vals.mean(), vals.std()
            row[f"{h}日胜率%"] = round((vals > 0).mean() * 100, 1)
            row[f"{h}日平均收益%"] = round(m * 100, 3)
            row[f"{h}日t值"] = round(m / (sd / len(vals) ** 0.5), 2) if sd else None
        # 逐年稳定性 (10 日口径): 多少年为正
        yrs = []
        for y in sorted(g["year"].unique().to_list()):
            sub = g.filter(pl.col("year") == y)["fwd_10"].drop_nulls()
            if len(sub) >= 5:
                yrs.append((sub.mean() > 0))
        row["10日逐年为正"] = f"{sum(yrs)}/{len(yrs)}" if yrs else "n/a"
        row["放量确认比例%"] = round(g["volume_confirmed"].mean() * 100, 1)
        row["平均形态分数"] = round(g["formed_quality"].mean(), 3)
        rows.append(row)
    return pl.DataFrame(rows).sort(["形态", "级别"])


def write_ext_table(df: pl.DataFrame, table_id: str, label: str) -> None:
    out = OUT_DIR / table_id
    out.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out / "part.parquet")
    config = {
        "id": table_id,
        "label": label,
        # ⚠️ 必须是 "snapshot": ext-data 只支持 snapshot / timeseries / dimension,
        #    未知 mode 会走 timeseries 路径 (data/ext_data/{id}/timeseries/**),
        #    找不到数据 → API 返回 total=0。
        "mode": "snapshot",
        "fields": [
            {"name": c, "dtype": _dtype(df[c]), "label": c} for c in df.columns
        ],
    }
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    print(f"  {table_id}: {df.height} 行, {len(df.columns)} 列")


def _dtype(col: pl.Series) -> str:
    t = col.dtype
    if t in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64):
        return "int"
    if t in (pl.Float32, pl.Float64):
        return "float"
    if t == pl.Boolean:
        return "bool"
    if t == pl.Date:
        return "date"
    return "string"


def main() -> int:
    print("读取事件表 ...")
    events = load_events()
    print(f"  {events.height} 行, {events['symbol'].n_unique()} 个板块, "
          f"{events['pattern'].n_unique()} 种形态")
    print(f"  日期范围: {events['breakout_date'].min()} ~ {events['breakout_date'].max()}")

    print("计算前瞻收益 (事后标签, 仅用于统计展示) ...")
    events = add_forward_returns(events)

    print("构建历史明细表 ...")
    history = build_history_table(events)
    write_ext_table(history, "ext_sector_pattern_history", "板块形态突破·历史事件")

    print("构建统计表 ...")
    stats = build_stats_table(events)
    write_ext_table(stats, "ext_sector_pattern_stats", "板块形态突破·形态统计")

    print()
    print("=== 形态统计 (10 日口径) ===")
    print(stats.select([
        "形态", "级别", "方向", "事件数", "10日胜率%", "10日平均收益%",
        "10日t值", "10日逐年为正",
    ]).sort("事件数", descending=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

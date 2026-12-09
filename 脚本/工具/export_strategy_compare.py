"""把所有测过的策略汇总成 TSP 可视化用的两张 ext-data 表。

## 为什么分两张表

ext-data `/rows` 接口单次上限 **20,000 行** (`limit: le=20000`)。
日频净值曲线每条约 1,100~2,650 行, 所以:

- **`ext_strategy_nav`** —— 精选 13 条日频净值曲线 (~1.8 万行), 给图表用。
  覆盖三大策略家族 (三层框架 / 轮动 / qlib ML) + 基准, 但不是全部。
- **`ext_strategy_metrics`** —— **每一个**测过的策略一行 (~40 行), 含完整指标
  与口径警告。**没有任何策略被隐藏** —— 图表放不下的, 表格里都有。

## ⚠️ 区间不同, 不能直接比

| 家族 | 区间 | 行数 |
|---|---|---|
| 三层框架 e2e | 2022-06-01 ~ 2026-12-03 | 1093 |
| qlib ML | 2020-01-02 ~ 2026-11-17 | 1665 |
| 轮动 | 2016-01-05 ~ 2026-11-30 | 2649 |

跨区间比净值曲线是误导的 (2020-2021 是牛市, 2022-2024 是熊市)。
页面提供「各自区间」与「共同区间」两种视图, 指标始终按**当前显示窗口**计算。

## 口径警告 (必须随数据一起呈现)

- 三层框架的「全样本白名单」变体**含选择偏误** (白名单从含测试期的全样本挖出),
  不能当样本外成绩。诚实的对照是 walk-forward 变体。
- qlib ML 曲线来自早前会话的 `mlruns` 产物, **未经本次会话的逐项审计**
  (未验证是否含未来数据、股票池口径为何)。列在表里但请勿与三层框架等同看待。
- 轮动策略的 `mom12m1m top5` 累计 **-82.99%**, 是明确失败的策略, 保留以作对照。

用法:
  .venv/bin/python 脚本/工具/export_strategy_compare.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

TSP_DATA = ROOT / "external" / "tick-stock-panel" / "data"
OUT_NAV = TSP_DATA / "ext_data" / "ext_strategy_nav"
OUT_MET = TSP_DATA / "ext_data" / "ext_strategy_metrics"

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
KLINE_INDEX = TSP_DATA / "kline_index_daily"

# ── 精选曲线: (显示名, 分类, 来源, 口径警告) ──
NAV_CURVES: list[tuple[str, str, str, str]] = [
    ("三层·动量基线", "三层框架", "e2e:v11_momentum", "纯基线, 不用任何形态信号"),
    ("三层·混合(全样本白名单)", "三层框架", "e2e:v11_hybrid",
     "⚠ 含选择偏误: 白名单从含测试期的全样本挖出"),
    ("三层·混合(walk-forward)", "三层框架", "e2e:wf_hybrid-walkforward",
     "诚实口径: 每年白名单只用该年之前的数据挖"),
    ("三层·混合+分数控仓(walk-forward)", "三层框架", "e2e:s2_shaperisk-wf",
     "形态分数→等风险仓位"),
    ("三层·混合+状态过滤(walk-forward)", "三层框架", "e2e:rg_regime-wf",
     "只在已验证大盘状态下交易"),
    ("三层·纯形态(walk-forward)", "三层框架", "e2e:wf_pattern-walkforward",
     "只买有形态信号的板块"),
    ("基准·等权板块", "基准", "calc:sector_ew", "全市场板块等权指数"),
    ("轮动·低波top20+择时", "轮动", "rot:nav_lowvol_top20_regime", ""),
    ("轮动·mom12m1m top5", "轮动", "rot:nav_mom12m1m_top5",
     "⚠ 明确失败: 累计 -82.99%"),
    ("ML·DoubleEnsemble+Alpha360", "qlib ML", "ml:DoubleEnsemble+Alpha360",
     "⚠ 未经本次审计, 口径未知"),
    ("ML·LightGBM+Alpha158", "qlib ML", "ml:LightGBM+Alpha158",
     "⚠ 未经本次审计, 口径未知"),
    ("ML·CatBoost+Alpha360", "qlib ML", "ml:CatBoost+Alpha360",
     "⚠ 未经本次审计, 口径未知"),
]


# ───────────────────────── 指标计算 ─────────────────────────

def metrics(nav: pl.Series, dates: pl.Series, per_year: float = 252.0) -> dict:
    """由净值序列算指标。

    ⚠️ `per_year` 是**每年有多少个观测点**。低频曲线 (周频/月频) 的相邻两点
    之间不是一天, 若仍按 √252 年化, 夏普会被严重高估 (月频能算出 3.68)。
    必须用真实的 per_year 年化。

    ⚠️ 低频曲线的最大回撤只在**调仓点**上度量, 盘中/期间的真实回撤更大。
    """
    v = nav.to_list()
    n = len(v)
    if n < 2 or v[0] == 0:
        return {}
    rets = [v[i] / v[i - 1] - 1 for i in range(1, n)]
    total = v[-1] / v[0] - 1
    days = (dates[-1] - dates[0]).days
    years = days / 365.25 if days > 0 else n / per_year
    ann = (v[-1] / v[0]) ** (1 / years) - 1 if years > 0 and v[-1] > 0 else float("nan")
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1)
    sd = var ** 0.5
    vol = sd * (per_year ** 0.5)
    sharpe = mean / sd * (per_year ** 0.5) if sd > 0 else float("nan")
    peak, mdd = v[0], 0.0
    for x in v:
        peak = max(peak, x)
        mdd = min(mdd, x / peak - 1)
    return {"total": total, "ann": ann, "vol": vol, "sharpe": sharpe, "mdd": mdd,
            "n_days": n, "start": dates[0], "end": dates[-1],
            "per_year": per_year}


def drawdown_series(nav: pl.Series) -> list[float]:
    v = nav.to_list()
    peak, out = v[0], []
    for x in v:
        peak = max(peak, x)
        out.append(x / peak - 1)
    return out


# ───────────────────────── 数据源加载 ─────────────────────────

def load_e2e(name: str) -> pl.DataFrame | None:
    p = ROOT / "reports" / "pattern_events" / f"{name}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p)
    if "date" not in d.columns or "nav" not in d.columns:
        return None
    return d.select([
        pl.col("date").cast(pl.Date),
        pl.col("nav").cast(pl.Float64),
    ]).sort("date")


def load_rot(name: str) -> pl.DataFrame | None:
    p = ROOT / "reports" / "stock_rotation" / f"{name}.csv"
    if not p.exists():
        return None
    d = pl.read_csv(p)
    # 首列是日期 (无表头), 第二列是绝对金额净值 (10 万起步)
    cols = d.columns
    d = d.rename({cols[0]: "date", cols[1]: "nav"})
    d = d.with_columns([
        pl.col("date").str.to_date("%Y-%m-%d", strict=False),
        pl.col("nav").cast(pl.Float64),
    ]).drop_nulls("date").sort("date")
    return d.select(["date", "nav"])


def load_ml(label: str) -> pl.DataFrame | None:
    p = ROOT / "reports" / "curves.csv"
    if not p.exists():
        return None
    d = pl.read_csv(p)
    d = d.filter(pl.col("label") == label)
    if d.height == 0:
        return None
    return d.select([
        pl.col("date").str.to_date("%Y-%m-%d", strict=False),
        pl.col("nav").cast(pl.Float64),
        # ⚠️ 低频曲线的 per_year 不是 252, 年化必须用它
        pl.col("per_year").cast(pl.Float64).first().alias("per_year"),
    ]).drop_nulls("date").sort("date")


def per_year_of(d: pl.DataFrame) -> float:
    """从数据里取每年观测点数; 日频曲线没有该列, 按 252 处理。"""
    if "per_year" in d.columns:
        v = d["per_year"][0]
        if v and v > 0:
            return float(v)
    return 252.0


def calc_sector_ew() -> pl.DataFrame | None:
    """全市场板块等权指数 (基准)。"""
    if not SECTOR_PARQUET.exists():
        return None
    d = pl.read_parquet(SECTOR_PARQUET).with_columns(pl.col("date").cast(pl.Date))
    daily = d.group_by("date").agg(pl.col("close").mean().alias("c")).sort("date")
    c = daily["c"].to_list()
    idx = [1.0]
    for i in range(1, len(c)):
        idx.append(idx[-1] * c[i] / c[i - 1])
    return pl.DataFrame({"date": daily["date"], "nav": idx})


def calc_hs300() -> pl.DataFrame | None:
    """沪深300 买入持有 (基准)。"""
    if not KLINE_INDEX.exists():
        return None
    d = pl.scan_parquet(str(KLINE_INDEX / "**" / "*.parquet")).filter(
        pl.col("symbol") == "000300.SH").select(["date", "close"]).collect()
    if d.height == 0:
        return None
    d = d.with_columns(pl.col("date").cast(pl.Date)).sort("date")
    c = d["close"].to_list()
    idx = [1.0]
    for i in range(1, len(c)):
        idx.append(idx[-1] * c[i] / c[i - 1])
    return pl.DataFrame({"date": d["date"], "nav": idx})


def resolve(src: str) -> pl.DataFrame | None:
    kind, _, key = src.partition(":")
    if kind == "e2e":
        return load_e2e(key)
    if kind == "rot":
        return load_rot(key)
    if kind == "ml":
        return load_ml(key)
    if kind == "calc":
        return calc_sector_ew() if key == "sector_ew" else calc_hs300()
    return None


# ───────────────────────── 主流程 ─────────────────────────

def main() -> None:
    nav_rows: list[pl.DataFrame] = []
    met_rows: list[dict] = []
    missing: list[str] = []

    # ── 1. 精选曲线 ──
    for name, group, src, note in NAV_CURVES:
        d = resolve(src)
        if d is None or d.height < 30:
            missing.append(f"{name} ({src})")
            continue
        d = d.sort("date")
        base = d["nav"][0]
        d = d.with_columns((pl.col("nav") / base).alias("nav"))
        d = d.with_columns(
            pl.Series("drawdown", drawdown_series(d["nav"])))
        nav_rows.append(d.with_columns([
            pl.lit(name).alias("策略"),
            pl.lit(group).alias("分类"),
            pl.lit(note).alias("口径"),
        ]).select(["策略", "分类", "date", "nav", "drawdown", "口径"])
            .rename({"date": "日期"}))
        m = metrics(d["nav"], d["date"], per_year_of(d))
        if m:
            met_rows.append({"策略": name, "分类": group, "上曲线": "是", **m,
                             "口径": note})

    # ── 2. 只进指标表、不进图表的策略 ──
    # 2a. e2e 的其他变体
    extra_e2e = [
        ("三层·纯形态(全样本白名单)", "e2e:v11_pattern",
         "⚠ 含选择偏误"),
        ("三层·混合(无个股回避)", "e2e:v11_hybrid_nosa",
         "消融: 关掉个股双顶过滤"),
        ("三层·混合+分数控仓(全样本白名单)", "e2e:sc_hybrid",
         "⚠ 含选择偏误"),
        ("三层·混合+状态过滤(全样本白名单)", "e2e:iso_full_regime",
         "隔离状态过滤净效果: +21.19% → +11.27%"),
    ]
    for name, src, note in extra_e2e:
        d = resolve(src)
        if d is None:
            missing.append(f"{name} ({src})")
            continue
        m = metrics(d["nav"], d["date"], per_year_of(d))
        if m:
            met_rows.append({"策略": name, "分类": "三层框架", "上曲线": "否",
                             **m, "口径": note})

    # 2b. 全部 15 个 qlib ML 模型
    curves_csv = ROOT / "reports" / "curves.csv"
    if curves_csv.exists():
        labels = pl.read_csv(curves_csv)["label"].unique().sort().to_list()
        for lb in labels:
            d = load_ml(lb)
            if d is None:
                continue
            m = metrics(d["nav"], d["date"], per_year_of(d))
            if m:
                note = "⚠ 未经本次审计, 口径未知"
                if m["per_year"] < 200:
                    note += (f"; 每年仅 {m['per_year']:.0f} 个观测点, "
                             "回撤只在调仓点度量, 真实回撤更大")
                met_rows.append({
                    "策略": f"ML·{lb}", "分类": "qlib ML", "上曲线": "否", **m,
                    "口径": note})

    # 2c. 轮动 top5 mom20 (区间短, 不进图表)
    d = resolve("rot:nav_top5_mom20")
    if d is not None:
        m = metrics(d["nav"], d["date"], per_year_of(d))
        if m:
            met_rows.append({"策略": "轮动·动量top5 mom20", "分类": "轮动",
                             "上曲线": "否", **m, "口径": "区间短 (2024 起)"})

    # 2d. 基准
    for nm, src, note in [("基准·沪深300买入持有", "calc:hs300", "指数基准"),
                          ("基准·等权板块", "calc:sector_ew", "全市场板块等权")]:
        d = resolve(src)
        if d is None:
            missing.append(f"{nm} ({src})")
            continue
        m = metrics(d["nav"], d["date"], per_year_of(d))
        if m:
            met_rows.append({"策略": nm, "分类": "基准", "上曲线": "否", **m,
                             "口径": note})

    if not nav_rows:
        raise SystemExit("没有可导出的净值曲线")

    # ── 3. 写表 ──
    nav = pl.concat(nav_rows).sort(["策略", "日期"])
    OUT_NAV.mkdir(parents=True, exist_ok=True)
    nav.write_parquet(OUT_NAV / "part.parquet")

    met = pl.DataFrame(met_rows)
    # 去重: 精选曲线与"全部 ML"循环会重复产出同名策略
    n_before = met.height
    met = met.unique(subset=["策略"], keep="first", maintain_order=True)
    if met.height < n_before:
        print(f"去重: {n_before} → {met.height} 行")
    met = met.with_columns([
        pl.col("start").cast(pl.Utf8).alias("区间起"),
        pl.col("end").cast(pl.Utf8).alias("区间止"),
        pl.col("total").alias("总收益"),
        pl.col("ann").alias("年化"),
        pl.col("vol").alias("年化波动"),
        pl.col("sharpe").alias("夏普"),
        pl.col("mdd").alias("最大回撤"),
        pl.col("n_days").alias("观测点数"),
        pl.col("per_year").round(1).alias("每年观测"),
    ]).select(["策略", "分类", "上曲线", "区间起", "区间止", "总收益", "年化",
               "年化波动", "夏普", "最大回撤", "观测点数", "每年观测", "口径"])
    met = met.sort(["分类", "总收益"], descending=[False, True])
    OUT_MET.mkdir(parents=True, exist_ok=True)
    met.write_parquet(OUT_MET / "part.parquet")

    nav_fields = [
        ("策略", "string", "策略"), ("分类", "string", "分类"),
        ("日期", "string", "日期"), ("nav", "float64", "净值"),
        ("drawdown", "float64", "回撤"), ("口径", "string", "口径"),
    ]
    (OUT_NAV / "config.json").write_text(json.dumps({
        "id": "ext_strategy_nav",
        "label": "策略净值曲线",
        "mode": "snapshot",
        "fields": [{"name": n, "dtype": t, "label": l} for n, t, l in nav_fields],
        "description": ("所有测过的策略的日频净值曲线 (各自区间起点归一为 1)。"
                        "⚠ 各策略区间不同, 跨区间比较有误导性 —— "
                        "请使用页面上的「共同区间」视图。"),
        "market_level": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    met_fields = [
        ("策略", "string", "策略"), ("分类", "string", "分类"),
        ("上曲线", "string", "上曲线"), ("区间起", "string", "区间起"),
        ("区间止", "string", "区间止"), ("总收益", "float64", "总收益"),
        ("年化", "float64", "年化"), ("年化波动", "float64", "年化波动"),
        ("夏普", "float64", "夏普"), ("最大回撤", "float64", "最大回撤"),
        ("观测点数", "int64", "观测点数"), ("每年观测", "float64", "每年观测"),
        ("口径", "string", "口径"),
    ]
    (OUT_MET / "config.json").write_text(json.dumps({
        "id": "ext_strategy_metrics",
        "label": "策略指标汇总",
        "mode": "snapshot",
        "fields": [{"name": n, "dtype": t, "label": l} for n, t, l in met_fields],
        "description": ("每一个测过的策略一行。图表放不下的都在这里。"
                        "指标按各策略**自己的区间**计算, 区间不同不可直接比。"),
        "market_level": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"净值曲线: {nav.height} 行 / {nav['策略'].n_unique()} 条 → {OUT_NAV}")
    print(f"指标汇总: {met.height} 行 → {OUT_MET}")
    if missing:
        print("\n⚠ 以下数据源缺失, 已跳过:")
        for m_ in missing:
            print("   ", m_)

    print("\n=== 指标汇总 (按分类) ===")
    with pl.Config(tbl_rows=60, tbl_width_chars=200, fmt_str_lengths=44):
        print(met.select(["策略", "分类", "区间起", "区间止", "总收益",
                          "年化", "夏普", "最大回撤", "每年观测"]))


if __name__ == "__main__":
    main()

"""ST 风险预警 —— 从财务数据提前识别"即将被 ST"的股票。

> 2026-12-10 ｜ 用户需求: "定期进行所有股票的财报审核, 阶段性地筛除掉那些快变成 ST 的股票"

## 为什么需要

A 股的 **ST / \*ST** 是**制度性**的:
  - 被 ST 后: 涨跌幅限制从 ±10% 变成 ±5% (创业板/科创板 ±20%)
  - 流动性枯竭、很多券商把它踢出可投标的
  - 连续亏损 → \*ST → 退市风险

**买入前不知道它会变 ST, 就等于承担了没被定价的尾部风险。**
本仓的 S14 反转策略尤其危险 —— 它专门买"跌得最惨"的股票, 而那正是
**财务暴雷 + 即将 ST** 的高发区。

## A 股 ST/退市的财务红线 (2024 年新规)

**财务类退市 (沪深主板)**
  1. 净利润为负 且 营业收入 < 3 亿元 → \*ST (原 1 亿元)
  2. 期末净资产为负 → \*ST
  3. 营业收入连续 2 年 < 3 亿元 → 终止上市
  4. 财报被出具无法表示意见/否定意见 → ST

**创业板/科创板 (更严)**
  1. 净利润为负 且 营业收入 < 1 亿元 → \*ST
  2. 期末净资产为负 → \*ST

**其他风险警示**
  - 银行/券商等金融业: 净利润为负 且 营收 < 10 亿 (需单独判断)
  - 连续 20 个交易日收盘价低于 1 元 → 面值退市
  - 连续 20 个交易日市值低于 5 亿 → 市值退市

## 本脚本的做法

不靠"猜", 而是**按规则逐条计算**, 输出每只股票的风险等级:

    等级 0: 安全        —— 无任何触发
    等级 1: 观察        —— 距某条红线只差一步 (预警缓冲)
    等级 2: 高危        —— 已触发或即将触发 (次年报/下季报就会 ST)

## 关键: point-in-time

只用 `announce_date <= 今天` 的财报 —— 严格无未来数据。
预警的"提前量"来自: 财年结束后到次年 4 月 30 日年报披露之间的窗口。

## 输出

    reports/pattern_events/st_risk_current.json    当前全市场预警名单
    reports/pattern_events/st_risk_history.json    历史各期预警名单 (用于回测验证)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

FIN_DIR = ROOT / "external/tick-stock-panel/data/financials"
INSTR = ROOT / "external/tick-stock-panel/data/instruments/part.parquet"

# 财务类退市门槛 (元)
REV_LIMIT_MAIN = 3e8       # 主板: 营收 < 3亿 且 净利为负
REV_LIMIT_GROWTH = 1e8     # 创业板/科创板: 营收 < 1亿 且 净利为负

# 预警缓冲: 距红线还有多远算"观察"
WARN_REV_RATIO = 1.30      # 营收在门槛的 1.3 倍以内 → 观察
WARN_LOSS_RATIO = 0.30     # 亏损额在门槛的 30% 以内 → 观察


def load_financials() -> pl.DataFrame:
    """合并 income + balance_sheet, 只保留年报 (period_end 是 12-31)。

    ⚠️ 合并只按 (symbol, period_end) —— **不能加 announce_date**:
       三张表的公告日有时不同 (重述/更正), 加上它只有 31% 能匹配上;
       只按 (symbol, period_end) 有 96.5%。
       point-in-time 由后面的 `announce_date <= asof` 过滤保证 ——
       取 income 的公告日 (更早, 更保守)。
    """
    inc = pl.read_parquet(FIN_DIR / "income/part.parquet").select([
        "symbol", "period_end", "announce_date", "revenue", "net_income",
    ])
    bs = pl.read_parquet(FIN_DIR / "balance_sheet/part.parquet").select([
        "symbol", "period_end", "total_equity", "total_assets",
    ])
    df = inc.join(bs, on=["symbol", "period_end"], how="left")
    return df


def board_of(symbol: str) -> str:
    code = symbol[:6]
    if code.startswith(("300", "301")):
        return "创业板"
    if code.startswith(("688", "689")):
        return "科创板"
    if code.startswith("8") or code.startswith("92"):
        return "北交所"
    return "主板"


def load_instruments() -> pl.DataFrame:
    return pl.read_parquet(INSTR)


def assess(df: pl.DataFrame, asof, use_quarterly: bool = True) -> pl.DataFrame:
    """给定 asof 日期, 计算每只股票的 ST 风险。

    严格 point-in-time: 只用 announce_date <= asof 的记录。

    use_quarterly=True 时额外用**最新的季报**做预警:
        Q1 (3-31) → 年化营收 = Q1×4
        Q2 (6-30) → 年化营收 = H1×2
        Q3 (9-30) → 年化营收 = 前三季×4/3
        净利同理年化
    这样能在**年报出来之前**几个月就发现"要 ST 了" —— 这是真正的提前量。
    """
    cutoff = pl.lit(asof)
    d = df.filter(pl.col("announce_date") <= cutoff)

    # 每只股票取**最新**的一份年报 (period_end 最大)
    annual = d.filter(pl.col("period_end").dt.month() == 12).sort(
        ["symbol", "period_end"])
    latest = annual.group_by("symbol").agg(
        pl.col("period_end").max().alias("period_end"),
        pl.col("announce_date").max().alias("announce_date"),
        pl.col("revenue").last().alias("revenue"),
        pl.col("net_income").last().alias("net_income"),
        pl.col("total_equity").last().alias("total_equity"),
        pl.col("total_assets").last().alias("total_assets"),
    )
    if latest.is_empty():
        return latest

    # ── 季报年化 (用于提前预警) ──
    if use_quarterly:
        q = d.filter(pl.col("period_end").dt.month().is_in([3, 6, 9])).sort(
            ["symbol", "period_end"])
        q = q.group_by("symbol").agg(
            pl.col("period_end").max().alias("q_period_end"),
            pl.col("announce_date").max().alias("q_announce_date"),
            pl.col("revenue").last().alias("q_revenue"),
            pl.col("net_income").last().alias("q_net_income"),
        )
        latest = latest.join(q, on="symbol", how="left")
        # 年化系数: Q1×4, Q2×2 (半年报), Q3×4/3
        factor = pl.when(pl.col("q_period_end").dt.month() == 3).then(4.0) \
            .when(pl.col("q_period_end").dt.month() == 6).then(2.0) \
            .when(pl.col("q_period_end").dt.month() == 9).then(4.0 / 3.0) \
            .otherwise(pl.lit(1.0))
        latest = latest.with_columns([
            (pl.col("q_revenue") * factor).alias("q_revenue_annual"),
            (pl.col("q_net_income") * factor).alias("q_net_income_annual"),
        ])
    else:
        latest = latest.with_columns([
            pl.lit(None).alias("q_period_end"),
            pl.lit(None).alias("q_announce_date"),
            pl.lit(None).alias("q_revenue"),
            pl.lit(None).alias("q_net_income"),
            pl.lit(None).alias("q_revenue_annual"),
            pl.lit(None).alias("q_net_income_annual"),
        ])

    latest = latest.with_columns(
        pl.col("symbol").map_elements(
            lambda s: board_of(s), return_dtype=pl.Utf8).alias("board"))
    latest = latest.with_columns(
        pl.when(pl.col("board").is_in(["创业板", "科创板"]))
        .then(pl.lit(REV_LIMIT_GROWTH))
        .otherwise(pl.lit(REV_LIMIT_MAIN)).alias("rev_limit"))

    # 规则判定 (年报口径)
    latest = latest.with_columns([
        ((pl.col("net_income") < 0) & (pl.col("revenue") < pl.col("rev_limit")))
        .alias("触发_财务类"),
        (pl.col("total_equity") < 0).alias("触发_净资产为负"),
        ((pl.col("net_income") < 0) &
         (pl.col("revenue") < pl.col("rev_limit") * WARN_REV_RATIO) &
         (pl.col("revenue") >= pl.col("rev_limit")))
        .alias("观察_营收接近"),
        ((pl.col("net_income") < 0) &
         (pl.col("net_income") > -pl.col("rev_limit") * WARN_LOSS_RATIO))
        .alias("观察_亏损较小"),
        ((pl.col("total_equity") >= 0) &
         (pl.col("total_equity") < pl.col("total_assets") * 0.05))
        .alias("观察_净资产极薄"),
        # 季报年化口径的触发 (真正的提前预警)
        ((pl.col("q_net_income_annual") < 0) &
         (pl.col("q_revenue_annual") < pl.col("rev_limit")))
        .alias("触发_季报年化"),
    ])

    latest = latest.with_columns(
        pl.when(pl.col("触发_财务类") | pl.col("触发_净资产为负"))
        .then(pl.lit(2))
        .when(pl.col("触发_季报年化"))
        .then(pl.lit(1.5))          # 季报年化触发 = "早期预警" (精度低但提前)
        .when(pl.col("观察_营收接近") | pl.col("观察_亏损较小") |
               pl.col("观察_净资产极薄"))
        .then(pl.lit(1))
        .otherwise(pl.lit(0)).alias("风险等级"))

    latest = latest.with_columns(
        pl.when(pl.col("风险等级") >= 2).then(pl.lit("高危"))
        .when(pl.col("风险等级") == 1.5).then(pl.lit("预警"))
        .when(pl.col("风险等级") == 1).then(pl.lit("观察"))
        .otherwise(pl.lit("安全")).alias("风险等级名"))
    return latest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="", help="评估基准日 (默认今天)")
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/st_risk_current.json"))
    args = ap.parse_args()

    import datetime as dt
    asof = (dt.date.fromisoformat(args.asof) if args.asof
            else dt.date.today())

    print("加载财务数据 ...", flush=True)
    df = load_financials()
    df = df.with_columns(
        pl.col("period_end").cast(pl.Utf8).str.to_date(),
        pl.col("announce_date").cast(pl.Utf8).str.to_date())
    print(f"  {df.height} 行, {df['symbol'].n_unique()} 只")

    inst = load_instruments()
    cur_st = set(inst.filter(
        pl.col("name").fill_null("").str.contains("ST"))["symbol"].to_list())
    print(f"  当前实际 ST 名单: {len(cur_st)} 只")

    print(f"\n=== 评估基准日 {asof} ===", flush=True)
    res = assess(df, asof)
    if res.is_empty():
        print("无数据")
        return 1
    res = res.with_columns(
        pl.col("symbol").is_in(list(cur_st)).alias("已是ST"))

    print("\n风险等级分布:")
    for row in res.group_by("风险等级名").agg(pl.len().alias("n")).sort("n", descending=True).iter_rows(named=True):
        print(f"  {row['风险等级名']:<6} {row['n']:>6} 只")

    def yi(v):
        """元 → 亿元, None 安全。"""
        return f"{v/1e8:>7.2f}亿" if v is not None and v == v else "      None"

    for tier, tname in (("高危", "高危"), ("预警", "预警"), ("观察", "观察")):
        sub = res.filter(pl.col("风险等级名") == tname)
        if not sub.height:
            continue
        hit = int(sub["已是ST"].sum())
        print(f"\n=== {tname} ({tier}) {sub.height} 只, 其中已是 ST {hit} 只 "
              f"({hit/sub.height:.0%}) ===")
        for r in sub.sort("revenue").head(12).iter_rows(named=True):
            mark = " [已是ST]" if r["已是ST"] else ""
            print(f"  {r['symbol']:<10} {r['board']:<5} 营收 {yi(r['revenue'])}  "
                  f"净利 {yi(r['net_income'])}  净资产 {yi(r['total_equity'])}  "
                  f"年报 {r['period_end']}{mark}")
            if r.get("q_period_end") and tier == "预警":
                print(f"      └ 季报({r['q_period_end']}) 年化: "
                      f"营收 {yi(r.get('q_revenue_annual'))}  "
                      f"净利 {yi(r.get('q_net_income_annual'))}")
        if sub.height > 12:
            print(f"  ... 共 {sub.height} 只 (完整名单见 JSON)")

    # 验证: 各档的精确率
    print("\n★ 规则验证 (各档里有多少已是 ST):")
    for tname in ("高危", "预警", "观察", "安全"):
        sub = res.filter(pl.col("风险等级名") == tname)
        if not sub.height:
            continue
        hit = int(sub["已是ST"].sum())
        print(f"  {tname:<4} {sub.height:>5} 只 → 已是 ST {hit:>4} 只 "
              f"({hit/sub.height:>5.0%})")

    out = {
        "asof": str(asof),
        "n_stocks": int(res.height),
        "n_current_st": len(cur_st),
        "level_counts": {r["风险等级名"]: r["n"] for r in
                         res.group_by("风险等级名").agg(pl.len().alias("n"))
                         .iter_rows(named=True)},
        "high_risk": [dict(r) for r in res.filter(pl.col("风险等级") >= 2)
                      .iter_rows(named=True)],
        "early_warning": [dict(r) for r in
                          res.filter(pl.col("风险等级") == 1.5).iter_rows(named=True)],
        "watch": [dict(r) for r in res.filter(pl.col("风险等级") == 1)
                  .iter_rows(named=True)],
        "rules": {
            "营收门槛_主板": REV_LIMIT_MAIN,
            "营收门槛_双创": REV_LIMIT_GROWTH,
            "净利润为负且营收低于门槛": "*ST",
            "期末净资产为负": "*ST",
            "季报年化触发": "早期预警 (精度低, 提前量长)",
        },
    }
    Path(args.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

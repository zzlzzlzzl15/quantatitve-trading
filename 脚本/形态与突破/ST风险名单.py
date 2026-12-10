"""生成**可被策略直接消费**的 ST 剔除名单 + 变化对比。

> 2026-12-10 ｜ 用户需求: "定期进行所有股票的财报审核, 阶段性地筛除掉那些快变成 ST 的股票"

## 产出三份文件

    reports/pattern_events/st_剔除名单.csv
        → 策略直接读这个: symbol + 风险等级 + 原因 + 建议动作
    reports/pattern_events/st_名单变化.json
        → 与上次跑对比: 新增高危 / 解除高危 (需要关注的变化)
    reports/pattern_events/st_名单变化.csv
        → 同样的人可读版本

## 为什么要有"变化对比"

定期跑的价值不只在于"当前名单", 更在于**变化**:
  - 新增高危 → 立刻从持仓里剔
  - 解除高危 → 说明财务改善了, 可以重新考虑

只给一个静态名单, 就得每次人工 diff。

## 用法

    .venv/bin/python 脚本/形态与突破/ST风险名单.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from ST风险预警 import assess, load_financials, load_instruments  # noqa: E402

OUT_DIR = ROOT / "reports" / "pattern_events"
CSV_OUT = OUT_DIR / "st_剔除名单.csv"
DIFF_JSON = OUT_DIR / "st_名单变化.json"
DIFF_CSV = OUT_DIR / "st_名单变化.csv"


def build(asof) -> pl.DataFrame:
    df = load_financials().with_columns(
        pl.col("period_end").cast(pl.Utf8).str.to_date(),
        pl.col("announce_date").cast(pl.Utf8).str.to_date())
    inst = load_instruments()
    cur_st = set(inst.filter(
        pl.col("name").fill_null("").str.contains("ST"))["symbol"].to_list())
    res = assess(df, asof)
    res = res.with_columns(
        pl.col("symbol").is_in(list(cur_st)).alias("已是ST"))

    # 原因说明
    res = res.with_columns(
        pl.when(pl.col("触发_财务类")).then(pl.lit("净利为负且营收低于门槛"))
        .when(pl.col("触发_净资产为负")).then(pl.lit("净资产为负"))
        .when(pl.col("触发_季报年化")).then(pl.lit("季报年化已触发(早期预警)"))
        .when(pl.col("观察_营收接近")).then(pl.lit("营收接近门槛"))
        .when(pl.col("观察_亏损较小")).then(pl.lit("小幅亏损"))
        .when(pl.col("观察_净资产极薄")).then(pl.lit("净资产极薄"))
        .otherwise(pl.lit("")).alias("原因"))

    # 建议动作
    res = res.with_columns(
        pl.when(pl.col("风险等级") >= 2).then(pl.lit("剔除_禁止买入"))
        .when(pl.col("风险等级") == 1.5).then(pl.lit("减仓_限制仓位"))
        .when(pl.col("风险等级") == 1).then(pl.lit("监控"))
        .otherwise(pl.lit("正常")).alias("建议动作"))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="")
    args = ap.parse_args()
    asof = date.fromisoformat(args.asof) if args.asof else date.today()

    res = build(asof)
    if res.is_empty():
        print("无数据")
        return 1

    # ── 剔除名单 (策略消费用) ──
    risky = res.filter(pl.col("风险等级") >= 1).select([
        "symbol", "风险等级", "风险等级名", "原因", "建议动作", "已是ST",
        "board", "revenue", "net_income", "total_equity",
        "period_end", "q_period_end", "q_revenue_annual", "q_net_income_annual",
    ]).sort(["风险等级", "revenue"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    risky.write_csv(CSV_OUT)

    print("=" * 76)
    print(f"ST 风险剔除名单 (基准日 {asof})")
    print("=" * 76)
    for lvl, name in ((2.0, "高危"), (1.5, "预警"), (1.0, "观察")):
        sub = risky.filter(pl.col("风险等级") == lvl)
        if not sub.height:
            continue
        hit = int(sub["已是ST"].sum())
        print(f"  {name:<4} {sub.height:>4} 只  (已是 ST {hit} 只, "
              f"{hit/sub.height:.0%})  → {sub['建议动作'][0]}")

    # ── 与上次对比 ──
    prev_path = OUT_DIR / "st_名单快照.json"
    cur_hi = set(risky.filter(pl.col("风险等级") >= 2)["symbol"].to_list())
    cur_warn = set(risky.filter(pl.col("风险等级") == 1.5)["symbol"].to_list())
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {}
    prev_hi = set(prev.get("high_risk", []))
    prev_warn = set(prev.get("early_warning", []))

    new_hi = sorted(cur_hi - prev_hi)
    gone_hi = sorted(prev_hi - cur_hi)
    new_warn = sorted(cur_warn - prev_warn)
    gone_warn = sorted(prev_warn - cur_warn)

    print("\n=== 与上次的变化 ===")
    if not prev:
        print("  (首次运行, 无历史对比)")
    else:
        print(f"  新增高危 {len(new_hi)} 只: "
              f"{', '.join(new_hi[:10])}{' ...' if len(new_hi) > 10 else ''}")
        print(f"  解除高危 {len(gone_hi)} 只: "
              f"{', '.join(gone_hi[:10])}{' ...' if len(gone_hi) > 10 else ''}")
        print(f"  新增预警 {len(new_warn)} 只: "
              f"{', '.join(new_warn[:10])}{' ...' if len(new_warn) > 10 else ''}")
        print(f"  解除预警 {len(gone_warn)} 只: "
              f"{', '.join(gone_warn[:10])}{' ...' if len(gone_warn) > 10 else ''}")

    diff_rows = (
        [{"symbol": s, "变化": "新增高危", "日期": str(asof)} for s in new_hi] +
        [{"symbol": s, "变化": "解除高危", "日期": str(asof)} for s in gone_hi] +
        [{"symbol": s, "变化": "新增预警", "日期": str(asof)} for s in new_warn] +
        [{"symbol": s, "变化": "解除预警", "日期": str(asof)} for s in gone_warn])
    if diff_rows:
        pl.DataFrame(diff_rows).write_csv(DIFF_CSV)
    DIFF_JSON.write_text(json.dumps({
        "asof": str(asof),
        "新增高危": new_hi, "解除高危": gone_hi,
        "新增预警": new_warn, "解除预警": gone_warn,
        "counts": {"高危": len(cur_hi), "预警": len(cur_warn)},
    }, ensure_ascii=False, indent=2))

    # 快照 (给下次对比)
    prev_path.write_text(json.dumps({
        "asof": str(asof),
        "high_risk": sorted(cur_hi),
        "early_warning": sorted(cur_warn),
    }, ensure_ascii=False, indent=2))

    print(f"\n已保存:")
    print(f"  {CSV_OUT}")
    print(f"  {DIFF_JSON}")
    print(f"  {DIFF_CSV}")
    print(f"  {prev_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

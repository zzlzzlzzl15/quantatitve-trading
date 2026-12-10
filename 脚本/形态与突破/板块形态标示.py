"""板块形态标示 —— 用价格行为检测器给板块打标签, 辅助交易员选股。

> 2026-12-10 ｜ 用户需求: "这个形态可以进行板块的形态标示, 用在这个里面,
> 这个对于交易员选股策略还是有用的"

## 定位: 这不是自动交易信号

本仓已 13 次证伪"形态 → 自动 alpha" (超额全部 ≈ 0)。
但**标示**是另一个用途, 价值不在自动收益, 而在:

    1. **快速定位**: 700 个板块里, 今天哪些在突破 / 哪些突破失败了
    2. **结构化证据**: 每条标示带证据链 (关键位/信号K质量/跟进确认)
    3. **统一口径**: 避免人工看图的主观差异

框架 (price-action-framework.md) 强调的三件事, 都在输出里:
    - 脉络 (市场状态): 强趋势 / 通道 / 交易区间 / 反转尝试
    - 关键位置: 已确认的 swing high/low
    - 证据链: 信号K质量 + 跟进确认

## 输出 (交易员直接可用)

    reports/sector_annotation/今日板块标示.csv      ← 先看这个
    reports/sector_annotation/板块形态历史.parquet   ← 全历史, 可回溯
    reports/sector_annotation/今日板块明细.json     ← 含证据链

## 用法

    .venv/bin/python 脚本/形态与突破/板块形态标示.py
    .venv/bin/python 脚本/形态与突破/板块形态标示.py --date 2026-12-08
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.patterns.price_action_breakout import (  # noqa: E402
    classify_context, generate_signals,
)

SECTOR_DIR = ROOT / "data" / "sector_index"
OUT_DIR = ROOT / "reports" / "sector_annotation"

# 板块日线从 2021-12-10 开始
START = "2021-12-10"


def load_sectors(min_days: int = 250) -> dict:
    """加载板块 OHLC 宽表 (date × sector)。"""
    d = pl.read_parquet(SECTOR_DIR / "daily.parquet").select(
        ["thscode", "date", "open", "high", "low", "close", "name", "tag"])
    d = d.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    pdf = d.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    meta = (pdf.drop_duplicates("thscode")
            .set_index("thscode")[["name", "tag"]])
    out = {}
    for c in ("open", "high", "low", "close"):
        w = pdf.pivot_table(index="date", columns="thscode", values=c,
                            aggfunc="first")
        w = w.apply(pd.to_numeric, errors="coerce").sort_index()
        out[c] = w
    # 只保留数据够长的板块 (上市不足 min_days 的形态不可靠)
    keep = out["close"].notna().sum(axis=0) >= min_days
    out = {k: v.loc[:, keep] for k, v in out.items()}
    meta = meta.loc[meta.index.intersection(out["close"].columns)]
    return out, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="", help="标示基准日 (默认最新)")
    ap.add_argument("--w-swing", type=int, default=5)
    ap.add_argument("--top", type=int, default=30, help="CSV 显示前 N 条")
    args = ap.parse_args()

    print("加载板块日线 ...", flush=True)
    ohlc, meta = load_sectors()
    px = ohlc["close"]
    n, m = px.shape
    print(f"  {n} 个交易日 ({px.index[0].date()} ~ {px.index[-1].date()}), "
          f"{m} 个板块")

    print("生成价格行为信号 (逐根K线突破关系) ...", flush=True)
    sig = generate_signals(px, ohlc, w_swing=args.w_swing)
    ctx = classify_context(px)
    print(f"  信号 {int((sig['direction'] != 0).sum())} 个")

    asof = pd.Timestamp(args.date) if args.date else px.index[-1]
    if asof not in px.index:
        cands = px.index[px.index <= asof]
        if len(cands) == 0:
            raise SystemExit(f"{asof.date()} 之前没有数据")
        asof = cands[-1]
    i = px.index.get_loc(asof)
    print(f"  基准日 {asof.date()} (第 {i} 根)")

    # ⚠️ generate_signals 的循环是 range(2, n-2) —— 最后 2 根没有信号,
    #    因为"跟进确认"需要 i+1 的数据。交易员视图要说明这一点,
    #    并自动回退到**最近一个可确认日**。
    if i > n - 3:
        i_conf = n - 3
        print(f"  ⚠️ {asof.date()} 是最后 2 根之一, 无法确认跟进 → "
              f"改用 {px.index[i_conf].date()} (最近可确认日)")
        i = i_conf
        asof = px.index[i]

    # ── 当日标示 ──
    rows = []
    for j, code in enumerate(px.columns):
        d = int(sig["direction"][i, j])
        if d == 0:
            continue
        c_now = px.iloc[i, j]
        if not np.isfinite(c_now):
            continue
        kl = sig["key_level"][i, j]
        # 距离关键位多远 (给交易员看"还有多少空间")
        dist = (c_now / kl - 1.0) if (np.isfinite(kl) and kl) else np.nan
        rows.append({
            "板块代码": code,
            "板块名称": meta.loc[code, "name"] if code in meta.index else "",
            "类型": meta.loc[code, "tag"] if code in meta.index else "",
            "方向": "多头突破" if d > 0 else "空头突破",
            "信号类型": sig["kind"][i, j],
            "脉络状态": ctx.iloc[i, j] if ctx.iloc[i, j] else "未知",
            "收盘": float(c_now),
            "关键位": float(kl) if np.isfinite(kl) else None,
            "距关键位": float(dist) if np.isfinite(dist) else None,
            "信号K质量": float(sig["quality"][i, j]),
            "跟进确认": bool(sig["follow_through"][i, j]),
            "日期": asof.date(),
        })

    if not rows:
        print("当日无信号")
        return 0
    today = pd.DataFrame(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 交易员视图: 按"信号类型 × 跟进"排序, 质量高的在前 ──
    today["_score"] = (today["信号K质量"].fillna(0) * 0.5 +
                       today["跟进确认"].astype(float) * 0.5)
    today = today.sort_values(["跟进确认", "_score"], ascending=False)

    print("\n" + "=" * 108)
    print(f"★ {asof.date()} 板块形态标示 (共 {len(today)} 个板块有信号)")
    print("=" * 108)
    for kind in ("突破成功", "突破失败"):
        sub = today[today["信号类型"] == kind]
        if sub.empty:
            continue
        print(f"\n【{kind}】{len(sub)} 个")
        print(f"{'板块':<16} {'方向':<8} {'脉络':<8} {'收盘':>9} "
              f"{'关键位':>9} {'距关键位':>9} {'质量':>6} {'跟进':>5}")
        for _, r in sub.head(args.top).iterrows():
            kl = f"{r['关键位']:,.1f}" if pd.notna(r["关键位"]) else "  -"
            ds = f"{r['距关键位']:+.2%}" if pd.notna(r["距关键位"]) else "  -"
            print(f"{str(r['板块名称'])[:15]:<16} {r['方向']:<8} "
                  f"{r['脉络状态']:<8} {r['收盘']:>9,.1f} {kl:>9} {ds:>9} "
                  f"{r['信号K质量']:>6.2f} {'是' if r['跟进确认'] else '否':>5}")

    # ── 脉络分布 ──
    print("\n" + "=" * 108)
    print("当日全板块脉络分布 (不是只看有信号的)")
    print("=" * 108)
    ctx_today = ctx.iloc[i]
    vc = ctx_today[ctx_today != ""].value_counts()
    tot = vc.sum()
    for k, v in vc.items():
        print(f"  {k:<8} {v:>4} 个板块 ({v/tot:.1%})")

    # ── 今日 vs 历史常态 (让交易员知道今天是否异常) ──
    n_ok = int((today["信号类型"] == "突破成功").sum())
    n_fail = int((today["信号类型"] == "突破失败").sum())
    print("\n" + "=" * 108)
    print("★ 今日 vs 历史常态 (判断今天是否异常)")
    print("=" * 108)
    print(f"  今日: 突破成功 {n_ok} 个 / 突破失败 {n_fail} 个 "
          f"(成功占比 {n_ok/max(n_ok+n_fail,1):.0%})")
    print(f"  历史常态 (2021-12~2026-12, {n} 个交易日): "
          f"突破成功 43% / 突破失败 52% / 逐根突破 5%")
    ratio = n_ok / max(n_ok + n_fail, 1)
    if ratio < 0.2:
        print("  → ⚠️ 成功占比**远低于**历史常态: 今日是普跌/突破集体失败的日子")
    elif ratio > 0.7:
        print("  → 成功占比**远高于**历史常态: 今日是普涨/突破集体成功的日子")
    else:
        print("  → 与历史常态接近, 无异常")

    # ── 保存 ──
    today.drop(columns=["_score"]).to_csv(
        OUT_DIR / "今日板块标示.csv", index=False)
    (OUT_DIR / "今日板块明细.json").write_text(
        json.dumps(today.drop(columns=["_score"]).to_dict("records"),
                   ensure_ascii=False, indent=2, default=str))

    # 全历史 (供回溯/统计)
    hist = []
    for ii in range(n):
        for j, code in enumerate(px.columns):
            d = int(sig["direction"][ii, j])
            if d == 0:
                continue
            c_now = px.iloc[ii, j]
            if not np.isfinite(c_now):
                continue
            kl = sig["key_level"][ii, j]
            hist.append({
                "date": px.index[ii], "sector": code,
                "direction": d, "kind": sig["kind"][ii, j],
                "context": ctx.iloc[ii, j] if ctx.iloc[ii, j] else "",
                "close": float(c_now),
                "key_level": float(kl) if np.isfinite(kl) else None,
                "quality": float(sig["quality"][ii, j]),
                "follow": bool(sig["follow_through"][ii, j]),
            })
    if hist:
        pl.from_pandas(pd.DataFrame(hist)).write_parquet(
            OUT_DIR / "板块形态历史.parquet")

    print(f"\n已保存:")
    print(f"  {OUT_DIR / '今日板块标示.csv'}  ({len(today)} 条)")
    print(f"  {OUT_DIR / '今日板块明细.json'}")
    print(f"  {OUT_DIR / '板块形态历史.parquet'}  ({len(hist)} 条)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

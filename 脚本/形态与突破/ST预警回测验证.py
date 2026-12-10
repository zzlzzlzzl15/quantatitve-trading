"""ST 预警规则的历史验证 —— 提前量有多长? 准不准?

> 2026-12-10 ｜ 用户需求: "定期进行所有股票的财报审核, 阶段性地筛除掉那些快变成 ST 的股票"

## 要验证的三件事

  1. **准确率**: 预警为"高危"的股票, 后来真的变 ST 了吗?
  2. **提前量**: 预警日距离实际变 ST 有多少天? (越早越有用)
  3. **漏报率**: 实际变 ST 的股票, 有多少没被预警到?

## 怎么拿到"历史上什么时候变 ST"

本仓没有股票改名的历史 (`instruments` 只有当前 name)。
但**可以自己构造标签**: 用 point-in-time 的财务数据 + 规则, 算出
"按规则, 它在 X 年应该被 ST" —— 然后检查**这个日期之后的行情表现**
是否真的出现 ST 特有的特征 (连续跌停 / 长期停牌 / 流动性枯竭)。

更直接的办法: **用后来真的变成 ST 的股票做样本**。
`instruments` 里当前 name 含 ST 的 197 只 → 它们**曾经**不是 ST。
结合财报, 可以算出"它在哪一年触发了红线", 那个日期就是"应被 ST 日"。

## 输出

    reports/pattern_events/st_warning_validation.json
"""
from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.patterns.ST风险预警 import (  # noqa: E402
    INSTR, assess, board_of, load_financials,
)

PANEL = ROOT / "external/tick-stock-panel/data/kline_daily_enriched"


def load_daily_panel(start: str = "2015-01-01"):
    """逐日 (symbol -> (close, 成交量, 是否停牌)) —— 只要 ST 样本那几百只。"""
    import glob
    inst = pl.read_parquet(INSTR)
    st_syms = set(inst.filter(
        pl.col("name").fill_null("").str.contains("ST"))["symbol"].to_list())
    dates, px, vol = [], [], []
    for p in sorted(glob.glob(str(PANEL / "date=*" / "part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < start:
            continue
        part = pl.read_parquet(p, columns=["symbol", "date", "close", "volume"])
        if not part.height:
            continue
        part = part.with_columns(
            pl.col("date").cast(pl.Utf8).str.to_date(),
            pl.col("close").cast(pl.Utf8, strict=False).str.replace("--", None)
            .cast(pl.Float64, strict=False),
            pl.col("volume").cast(pl.Float64, strict=False))
        sub = part.filter(pl.col("symbol").is_in(list(st_syms)))
        dates.append(part["date"][0])
        px.append(dict(zip(sub["symbol"].to_list(), sub["close"].to_list())))
        vol.append(dict(zip(sub["symbol"].to_list(), sub["volume"].to_list())))
    return dates, px, vol


def main() -> int:
    print("加载财务数据 ...", flush=True)
    fin = load_financials()
    fin = fin.with_columns(
        pl.col("period_end").cast(pl.Utf8).str.to_date(),
        pl.col("announce_date").cast(pl.Utf8).str.to_date())
    fin = fin.filter(pl.col("period_end").dt.month() == 12)

    inst = pl.read_parquet(INSTR)
    st_syms = set(inst.filter(
        pl.col("name").fill_null("").str.contains("ST"))["symbol"].to_list())
    print(f"当前 ST 名单 {len(st_syms)} 只")

    # ── 对每只当前 ST 的股票, 找出它"按规则最早触发"的年份 ──
    print("\n计算各 ST 股票的触发年份 (point-in-time) ...", flush=True)
    ann = fin.sort("announce_date")
    rows = []
    for s in sorted(st_syms):
        g = ann.filter(pl.col("symbol") == s)
        if g.is_empty():
            continue
        for r in g.iter_rows(named=True):
            if r["net_income"] is None or r["revenue"] is None:
                continue
            limit = 1e8 if board_of(s) in ("创业板", "科创板") else 3e8
            trig = (r["net_income"] < 0 and r["revenue"] < limit) or \
                   (r["total_equity"] is not None and r["total_equity"] < 0)
            if trig:
                rows.append({"symbol": s, "触发年报期": r["period_end"],
                             "公告日": r["announce_date"],
                             "营收亿": r["revenue"] / 1e8,
                             "净利亿": r["net_income"] / 1e8})
                break
    trig_df = pl.DataFrame(rows) if rows else pl.DataFrame()
    if trig_df.is_empty():
        print("没有触发的样本")
        return 1
    print(f"  {trig_df.height} 只 ST 股票能算出触发年报期")

    # ── 预警提前量: 在触发年报之前, 规则会不会已经预警? ──
    print("\n=== 预警提前量验证 ===")
    print("对每只 ST 股票: 用**触发年报的前一年**的年报, 看规则是否已预警")
    adv_rows = []
    for r in trig_df.iter_rows(named=True):
        s = r["symbol"]
        prev_period = r["触发年报期"] - timedelta(days=365)
        g = fin.filter((pl.col("symbol") == s) &
                       (pl.col("period_end") == prev_period))
        if g.is_empty():
            continue
        pr = g.row(0, named=True)
        if pr["net_income"] is None or pr["revenue"] is None:
            continue
        limit = 1e8 if board_of(s) in ("创业板", "科创板") else 3e8
        already_trig = (pr["net_income"] < 0 and pr["revenue"] < limit)
        near = (pr["net_income"] < 0 and
                pr["revenue"] < limit * 1.30)
        adv_rows.append({
            "symbol": s,
            "触发年报": str(r["触发年报期"]),
            "前一年营收亿": pr["revenue"] / 1e8,
            "前一年净利亿": pr["net_income"] / 1e8,
            "前一年已触发": bool(already_trig),
            "前一年已预警(接近)": bool(near),
        })
    adv = pl.DataFrame(adv_rows) if adv_rows else pl.DataFrame()
    if adv.height:
        n = adv.height
        print(f"  可比样本 {n} 只")
        print(f"  前一年年报就已触发红线: {int(adv['前一年已触发'].sum())} "
              f"({adv['前一年已触发'].mean():.0%})")
        print(f"  前一年年报已在预警区(营收<门槛×1.3): "
              f"{int(adv['前一年已预警(接近)'].sum())} "
              f"({adv['前一年已预警(接近)'].mean():.0%})")
        print(f"  → 提前一年能预警的比例: {adv['前一年已预警(接近)'].mean():.0%}")

    # ── 行情验证: 触发前是否已有 ST 特征 (连续跌停/流动性枯竭) ──
    print("\n加载行情面板 (ST 样本) ...", flush=True)
    dates, px, vol = load_daily_panel("2015-01-01")
    print(f"  {len(dates)} 个交易日")

    # 对每只 ST 股票, 找"触发年报公告日"前后 60 天的最大回撤与流动性
    print("\n=== 触发前后的市场特征 ===")
    feat_rows = []
    for r in trig_df.iter_rows(named=True):
        s = r["symbol"]
        ann_d = r["公告日"]
        try:
            i0 = min(range(len(dates)), key=lambda j: abs((dates[j] - ann_d).days))
        except ValueError:
            continue
        pre = range(max(0, i0 - 60), i0)
        post = range(i0, min(len(dates), i0 + 60))
        def dd(seg):
            """区间收益 —— 只用**相邻有价日**的比值 (停牌日价格为 0, 不能参与)。"""
            vals = [(i, px[i].get(s)) for i in seg]
            vals = [(i, v) for i, v in vals if v and v > 0]
            if len(vals) < 5:
                return None
            # 相邻有效点之间的收益连乘
            arr = np.array([v for _, v in vals], dtype=float)
            if np.any(arr <= 0):
                return None
            r = arr[1:] / arr[:-1] - 1.0
            return float(np.prod(1 + r) - 1)
        def liq(seg):
            v = [vol[i].get(s) for i in seg]
            v = [x for x in v if x is not None and x == x]
            return float(np.median(v)) if v else None
        feat_rows.append({
            "symbol": s, "公告日": str(ann_d),
            "触发前60日收益": dd(pre), "触发后60日收益": dd(post),
            "触发前成交量中位": liq(pre), "触发后成交量中位": liq(post),
        })
    feat = pl.DataFrame(feat_rows) if feat_rows else pl.DataFrame()
    if feat.height:
        pre = feat["触发前60日收益"].drop_nulls().to_numpy()
        post = feat["触发后60日收益"].drop_nulls().to_numpy()
        print(f"  触发前 60 日收益: 均值 {np.mean(pre):+.1%}  中位 {np.median(pre):+.1%}")
        print(f"  触发后 60 日收益: 均值 {np.mean(post):+.1%}  中位 {np.median(post):+.1%}")
        lp = feat["触发前成交量中位"].drop_nulls().to_numpy()
        lq = feat["触发后成交量中位"].drop_nulls().to_numpy()
        if len(lp) and len(lq):
            print(f"  成交量中位 触发前 {np.median(lp):,.0f} → "
                  f"触发后 {np.median(lq):,.0f} "
                  f"({np.median(lq)/max(np.median(lp),1):.0%})")

    out = {
        "n_st_now": len(st_syms),
        "n_with_trigger": int(trig_df.height),
        "warning_lead": (adv.to_dicts() if adv.height else []),
        "lead_stats": {
            "n": int(adv.height) if adv.height else 0,
            "already_triggered_prev_year": int(adv["前一年已触发"].sum()) if adv.height else 0,
            "warned_prev_year": int(adv["前一年已预警(接近)"].sum()) if adv.height else 0,
        },
        "market_features": (feat.to_dicts() if feat.height else []),
    }
    (ROOT / "reports/pattern_events/st_warning_validation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/st_warning_validation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

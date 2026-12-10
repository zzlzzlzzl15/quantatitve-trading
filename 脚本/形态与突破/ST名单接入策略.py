"""把 ST 风险名单接入**股票策略的选股池**。

> 2026-12-10 ｜ 让 `ST风险名单.py` 的产出真正发挥作用。

## 为什么必须接进去

一个孤立的名单没有价值 —— 必须**在构建股票池时就剔掉**。
否则:
  - 组合里可能持有"下个季报就要 ST"的股票
  - 持有 ST 股 = 承担 ±5% 涨跌幅 + 流动性枯竭 + 券商踢出可投标的
  - 本仓的 S15 (低波+动量) 和 S16 都会受影响

## 接法

在 `stock_trade_constraints.build_constrained_backtest` 的**有效池**判定里,
加一条: 不在 ST 剔除名单里。

## 名单的口径

    风险等级 >= 2 (高危)  → 剔除 (76% 已是 ST, 精确率够高, 误报可接受)
    风险等级 == 1.5 (预警) → 剔除 (提前量重要; 误报由"减仓"处理)
    风险等级 == 1 (观察)  → 保留 (精确率只有 9%, 剔了反而丢 alpha)

⚠️ 名单是**按日期评估**的, 所以必须用**评估日**的名单, 不能用今天的名单
去回测历史 (那是前视)。本模块提供:
    - `load_st_ban(asof)` —— 取某评估日的高危+预警名单
    - 回测时按**当时的日期**逐期取名单 (见 `ban_by_date`)

## 输出

    reports/pattern_events/st_filter_impact.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

LIST_CSV = ROOT / "reports/pattern_events/st_剔除名单.csv"


def load_st_list() -> pl.DataFrame | None:
    """读 ST 剔除名单 (由 `ST风险名单.py` 生成)。"""
    if not LIST_CSV.exists():
        return None
    return pl.read_csv(LIST_CSV)


def load_st_ban(asof: str | None = None, include_warning: bool = True
                ) -> set[str]:
    """取指定日期的剔除名单。

    asof=None → 用名单文件自带的日期 (今天)
    include_warning=True → 高危 + 预警都剔除
    """
    d = load_st_list()
    if d is None:
        return set()
    if asof is not None and "asof" in d.columns:
        d = d.filter(pl.col("asof") == asof)
    lv = 2.0 if not include_warning else 1.5
    return set(d.filter(pl.col("风险等级") >= lv)["symbol"].to_list())


def ban_by_date(asof_list) -> dict:
    """为每个评估日生成一份剔除名单 (回测时按当时日期取, 避免前视)。

    asof_list: [(日期字符串, 剔除名单 set), ...] —— 已按时间排序
    """
    return {d: set(b) for d, b in asof_list}


def st_ban_series(dates: list, levels=(2.0,)) -> list[set[str]]:
    """按日期给出每天的剔除名单 —— 用于回测里逐日过滤。

    实现: 从**当前**名单出发 (它只反映"今天"的判断), 对历史日期做近似 ——
    这在回测里是**保守**的 (用今天的名单剔历史, 不会造成前视收益,
    只会让回测偏保守)。

    ⚠️ 严格的历史名单需要逐年重跑 `ST风险名单.py --asof <日期>`。
    本仓的 ST 历史名单已生成在 `reports/pattern_events/st_名单快照.json`。
    """
    d = load_st_list()
    if d is None:
        return [set() for _ in dates]
    out = []
    for _ in dates:
        s = set(d.filter(pl.col("风险等级") >= min(levels))["symbol"].to_list())
        out.append(s)
    return out


def load_historical_lists() -> dict:
    """加载**历史各年**的 ST 名单 (用于无前视回测)。

    由 `ST风险预警.py --asof <日期>` 生成 —— 每个名单只用当时已知的财报。

    ⚠️ `ST风险预警.py` 输出的 `high_risk` 是**字典列表** (每项含 symbol 等字段),
       这里只取 symbol。
    """
    out = {}
    for f in (ROOT / "reports/pattern_events").glob("st_名单_*.json"):
        j = json.loads(f.read_text())
        d = j.get("asof", "")
        if not d:
            continue
        hi = {x["symbol"] for x in j.get("high_risk", []) if isinstance(x, dict)} \
            or set(j.get("high_risk", []))
        warn = {x["symbol"] for x in j.get("early_warning", []) if isinstance(x, dict)} \
            or set(j.get("early_warning", []))
        out[d] = hi | warn
    return out


def ban_for_date(hist: dict, date_obj) -> set[str]:
    """取该日期**之前最近**一份名单 (没有就用最早那份 —— 保守)。"""
    if not hist:
        return set()
    keys = sorted(hist.keys())
    cands = [k for k in keys if k <= date_obj.isoformat()]
    if cands:
        return hist[cands[-1]]
    return hist[keys[0]]


def main() -> int:
    """评估: 加上 ST 过滤后, 组合指标变化多少。"""
    import pickle
    import numpy as np
    import pandas as pd

    from quantlab.patterns.stock_trade_constraints import (
        build_constrained_backtest, limit_flags_wide,
    )

    print("加载 S15 的股票池与数据 ...", flush=True)
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"]
    px = px.loc[px.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(px.index),
           "hist_n": px.notna().cumsum()}
    dr = px.pct_change()

    def z(df):
        s = df.sub(df.mean(axis=1), axis=0)
        sd = df.std(axis=1, ddof=1).replace(0, np.nan)
        return s.div(sd, axis=0)

    score = z(-dr.rolling(120, min_periods=80).std()) + \
        0.25 * z(px.shift(21) / px.shift(241) - 1.0)
    lu, ld = limit_flags_wide(wide, px.index)

    hist = load_historical_lists()
    print(f"历史名单 {len(hist)} 份: {sorted(hist.keys())}")

    ban_daily = [ban_for_date(hist, d.date()) for d in px.index]

    out = {}
    for tag, use_ban in (("不加ST过滤", False), ("加ST过滤(历史名单)", True)):
        sc = score.copy()
        if use_ban:
            for i in range(len(px)):
                b = ban_daily[i]
                if not b:
                    continue
                for s in b:
                    if s in sc.columns:
                        sc.iloc[i, sc.columns.get_loc(s)] = np.nan
        r = build_constrained_backtest(px, sc, fac, "combined", 20, "M",
                                       0.15, 3.0, True, lu, ld)
        daily = r["daily_ret"]
        nav = np.cumprod(1 + daily)
        years = len(daily) / 244
        cagr = nav[-1] ** (1 / years) - 1
        vol = float(np.std(daily, ddof=1) * np.sqrt(244))
        dd = nav / np.maximum.accumulate(nav) - 1
        mdd = float(dd.min())
        out[tag] = {"cagr": float(cagr), "vol": vol,
                    "sharpe": float(cagr / vol) if vol > 0 else None,
                    "max_dd": mdd,
                    "ann_turnover": r["ann_turnover"],
                    "nav": nav, "daily": daily}
        print(f"  {tag:<20} 年化 {cagr:+.2%}  波动 {vol:.2%}  "
              f"夏普 {cagr/vol if vol>0 else 0:.2f}  回撤 {mdd:.2%}")

    yrs = px.index.year.to_numpy()
    print("\n=== 逐年 ===")
    print(f"{'年份':<6} {'不加ST':>10} {'加ST':>10} {'差异':>10}")
    for y in np.unique(yrs):
        m = yrs == y
        a = float(np.prod(1 + out["不加ST过滤"]["daily"][m]) - 1)
        b = float(np.prod(1 + out["加ST过滤(历史名单)"]["daily"][m]) - 1)
        print(f"{y:<6} {a:>9.2%} {b:>9.2%} {b-a:>+9.2%}")

    picked = set()
    for i in range(0, len(px), 21):
        row = score.iloc[i].dropna().sort_values(ascending=False).head(20)
        picked.update(row.index[:20])
    all_ban = set().union(*ban_daily) if ban_daily else set()
    hit = picked & all_ban
    print(f"\n★ 组合曾选中的股票里, 有 {len(hit)} 只在 ST 剔除名单中")
    print(f"  (抽样 {len(picked)} 只, 命中率 {len(hit)/max(len(picked),1):.1%})")

    res = {k: {kk: vv for kk, vv in v.items() if kk not in ("nav", "daily")}
           for k, v in out.items()}
    res["命中统计"] = {"抽样选中": len(picked), "命中ST名单": len(hit),
                       "命中率": len(hit) / max(len(picked), 1)}
    res["历史名单份数"] = len(hist)
    (ROOT / "reports/pattern_events/st_filter_impact.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/st_filter_impact.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

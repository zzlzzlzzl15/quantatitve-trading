"""把板块价格行为标示导出到 TSP 的 ext_data 表 (给前端页面用)。

> 2026-12-11 ｜ 用户需求: "我让你在 tsp 里面展示"

## 集成方式 (沿用 ext_pattern_scan 的既有先例)

    数据: external/tick-stock-panel/data/ext_data/ext_sector_price_action/
            config.json    ← 表结构 (中文列名) + 描述
            part.parquet   ← 数据
    前端: frontend/src/custom/sector-price-action/   ← 页面

`ext_pattern_scan` 就是同样的结构 (板块代码 881132.TI + 中文列名), 已被
`frontend/src/custom/pattern-scan/` 消费。

## 与 ext_pattern_scan 的区别

| | ext_pattern_scan (已有) | 本表 (新增) |
|---|---|---|
| 检测对象 | **个股**的颈线放量突破 | **板块指数**的逐根K线突破关系 |
| 方法论 | 日本蜡烛图几何形态 | Al Brooks 价格行为框架 |
| 回答 | "哪些个股形态突破" | "**哪些板块**在突破/突破失败, 处于什么脉络" |
| 优势 | 覆盖个股 | **覆盖面广** (705 个板块), 且**状态可比** |

## ⚠️ 一个必须说清的限制

本表的标示**不是自动交易信号** —— 本仓已 13 次证伪"形态 → 自动 alpha"
(超额全部 ≈ 0)。它的用途是**辅助交易员选股**: 快速定位 + 结构化证据。

## 输出

    external/tick-stock-panel/data/ext_data/ext_sector_price_action/
        config.json
        part.parquet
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
OUT_DIR = (ROOT / "external/tick-stock-panel/data/ext_data"
           / "ext_sector_price_action")

TABLE_ID = "ext_sector_price_action"
LABEL = "板块价格行为(突破关系)"

# 列定义: 名称, dtype, 中文标签
FIELDS = [
    ("symbol", "string", "板块代码"),
    ("name", "string", "板块名称"),
    ("code", "string", "纯代码"),
    ("维度", "string", "概念/行业"),
    ("方向", "string", "突破方向"),
    ("信号类型", "string", "突破成功/突破失败"),
    ("脉络状态", "string", "市场脉络"),
    ("收盘", "float64", "收盘价"),
    ("关键位", "float64", "被突破的关键位"),
    ("距关键位", "float64", "距关键位幅度"),
    ("信号K质量", "float64", "信号K质量"),
    ("跟进确认", "boolean", "跟进K确认"),
    ("成分股数", "int64", "成分股数"),
    ("信号日", "string", "信号日"),
]


def load_sectors(min_days: int = 250):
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
        out[c] = w.apply(pd.to_numeric, errors="coerce").sort_index()
    keep = out["close"].notna().sum(axis=0) >= min_days
    out = {k: v.loc[:, keep] for k, v in out.items()}
    meta = meta.loc[meta.index.intersection(out["close"].columns)]
    return out, meta


def member_counts() -> dict:
    """每个板块的成分股数。

    ⚠️ group_by 后取计数列要用 ["len"] 之外的写法 —— polars 的
       group_by(...).len() 返回的列名是 "len", 但直接 ["len"] 在某些
       版本上取不到; 用 agg 显式命名最稳。
    """
    c = pl.read_parquet(SECTOR_DIR / "constituents.parquet")
    g = c.group_by("sector").agg(pl.len().alias("n"))
    return dict(zip(g["sector"].to_list(), g["n"].to_list()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-swing", type=int, default=5)
    ap.add_argument("--history-days", type=int, default=120,
                    help="保留最近多少个交易日的信号 (快照表不宜过大)")
    args = ap.parse_args()

    print("加载板块日线 ...", flush=True)
    ohlc, meta = load_sectors()
    px = ohlc["close"]
    n, m = px.shape
    print(f"  {n} 个交易日, {m} 个板块")

    print("生成价格行为信号 ...", flush=True)
    sig = generate_signals(px, ohlc, w_swing=args.w_swing)
    ctx = classify_context(px)
    members = member_counts()

    # ── 收集最近 N 个交易日的信号 (做快照表) ──
    start_i = max(n - args.history_days, 2)
    rows = []
    for i in range(start_i, n - 2):
        for j, code in enumerate(px.columns):
            d = int(sig["direction"][i, j])
            if d == 0:
                continue
            c_now = px.iloc[i, j]
            if not np.isfinite(c_now):
                continue
            kl = sig["key_level"][i, j]
            dist = (c_now / kl - 1.0) if (np.isfinite(kl) and kl) else np.nan
            ctx_v = ctx.iloc[i, j]
            rows.append({
                "symbol": code,
                "name": (meta.loc[code, "name"] if code in meta.index
                         else str(code)),
                "code": str(code).split(".")[0],
                "维度": (meta.loc[code, "tag"] if code in meta.index else ""),
                "方向": "多头突破" if d > 0 else "空头突破",
                "信号类型": sig["kind"][i, j],
                "脉络状态": ctx_v if ctx_v else "未知",
                "收盘": float(c_now),
                "关键位": float(kl) if np.isfinite(kl) else None,
                "距关键位": float(dist) if np.isfinite(dist) else None,
                "信号K质量": float(sig["quality"][i, j]),
                "跟进确认": bool(sig["follow_through"][i, j]),
                "成分股数": int(members.get(code, 0)),
                "信号日": str(px.index[i].date()),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("无信号")
    # 最新信号日优先, 其次按质量
    df["_d"] = df["信号日"]
    df = df.sort_values(["_d", "信号K质量"], ascending=[False, False])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pl.from_pandas(df.drop(columns=["_d"])).write_parquet(
        OUT_DIR / "part.parquet")

    config = {
        "id": TABLE_ID,
        "label": LABEL,
        "mode": "snapshot",
        "fields": [{"name": nm, "dtype": dt, "label": lb} for nm, dt, lb in FIELDS],
        "description": (
            "板块指数的**逐根K线突破关系**标示 (Al Brooks 价格行为框架)。"
            "两种信号: "
            "**突破成功** = 收盘实体越过已确认的 swing 关键位 (前一根还在其下, 是真穿越); "
            "**突破失败** = 触及关键位但收盘收回 (长影线, 框架视其为失败突破的痕迹)。"
            "脉络状态 = 强趋势/通道/交易区间/反转尝试 (由 60日效率比 + 20日回撤深度 + 偏离60日均线 判定, "
            "**刻意不使用突破相关信息, 避免与信号同义反复**)。"
            "证据链 = 关键位 + 信号K质量 + 跟进K确认。"
            "⚠️ **这不是自动交易信号** —— 本仓已 13 次证伪形态类信号的自动 alpha "
            "(超额全部≈0); 本表用于**辅助选股**: 快速定位 + 结构化证据。"
            "方法论来源: external/refs/Price-action-analysis (MPL-2.0, 只读研读); "
            "实现: 脚本/形态与突破/price_action_breakout.py; "
            "导出: 脚本/形态与突破/导出板块标示到TSP.py"
        ),
        "symbol_map": {"type": "mapped", "col": "symbol"},
        "code_map": {"type": "computed", "from": "symbol",
                     "method": "strip_exchange"},
        "market_level": False,
    }
    (OUT_DIR / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2))

    print(f"\n已写入 TSP ext_data 表:")
    print(f"  {OUT_DIR / 'part.parquet'}  ({len(df)} 行)")
    print(f"  {OUT_DIR / 'config.json'}")
    print(f"\n信号日范围: {df['信号日'].min()} ~ {df['信号日'].max()}")
    print(f"按类型: {df['信号类型'].value_counts().to_dict()}")
    print(f"按维度: {df['维度'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

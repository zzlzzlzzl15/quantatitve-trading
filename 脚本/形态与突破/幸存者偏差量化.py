#!/usr/bin/env python3
"""量化 qlib `csi300.txt` 的**幸存者偏差**到底有多大。

## 已确认的事实

`~/.qlib/qlib_data/cn_data_akshare/instruments/` 里只有**一个** `csi300.txt`,
**没有历史快照** (`csi300_YYYYMMDD.txt`)。
→ qlib 回测 2020-2026 时用的都是**今天的**沪深300 成分,
   已经死掉/被剔除的股票**根本不在宇宙里**。

## 本脚本量化这个偏差

用本仓的**全历史含退市**面板:
  1. 取 qlib 的 csi300.txt 当前成分
  2. 在 2020-2026 每一天, 用**当日实际存在**的股票里, 算出:
     - qlib 成分中当日存在的比例 (存活率)
     - 当日实际存在的全部股票里, qlib 成分覆盖的比例
  3. 用"存活到今天的股票"重建一个组合, 与"全市场等权"对比年化
     → 这就是幸存者偏差贡献的收益

## 输出

    reports/pattern_events/survivorship_impact.json
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244


def main() -> int:
    # ── qlib 的当前 csi300 成分 ──
    qlib_file = Path.home() / ".qlib/qlib_data/cn_data_akshare/instruments/csi300.txt"
    qlib_set = set()
    for ln in qlib_file.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        code = ln.split("\t")[0].strip()
        # qlib 用 SH600000, 本仓用 600000.SH → 统一到本仓格式
        if len(code) == 8 and code[:2] in ("SH", "SZ"):
            code = f"{code[2:]}.{code[:2]}"
        qlib_set.add(code)
    print(f"qlib csi300.txt: {len(qlib_set)} 只 (单一静态文件, 无历史快照)")
    print(f"  例: {sorted(qlib_set)[:5]}")

    # ── 本仓面板: 逐日 (symbol -> close) + 与 qlib 成分的交集 ──
    print("\n扫描本仓面板 ...", flush=True)
    import polars as pl
    dates: list = []
    rows: list[dict] = []
    alive_q: list[float] = []      # 当日存在的 qlib 成分比例
    cover_q: list[float] = []      # qlib 成分占当日全部的比例
    for p in sorted(glob.glob(str(ROOT / "external/tick-stock-panel/data/"
                                    "kline_daily_enriched/date=*/part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < "2020-01-02":
            continue
        part = pl.read_parquet(p, columns=["symbol", "date", "close"])
        if not part.height:
            continue
        part = part.with_columns(pl.col("date").cast(pl.Utf8).str.to_date(),
                               pl.col("close").cast(pl.Utf8, strict=False)
                               .str.replace("--", None)
                               .cast(pl.Float64, strict=False))
        syms = part["symbol"].to_list()
        cls = part["close"].to_list()
        m = {s: c for s, c in zip(syms, cls) if c is not None and c > 0}
        dates.append(part["date"][0])
        rows.append(m)
        n_q = sum(1 for s in m if s in qlib_set)
        alive_q.append(n_q / max(len(qlib_set), 1))
        cover_q.append(n_q / max(len(m), 1))

    print(f"  {len(dates)} 个交易日")
    print(f"\n=== qlib csi300 成分的存活率 ===")
    print(f"  当日存在的 qlib 成分占**全部 300 只**的比例:")
    print(f"    均值 {np.mean(alive_q):.1%}  最小 {np.min(alive_q):.1%}  "
          f"最大 {np.max(alive_q):.1%}")
    print(f"  qlib 成分占当日**全部 A 股**的比例:")
    print(f"    均值 {np.mean(cover_q):.2%}  最大 {np.max(cover_q):.2%}")
    print(f"  → 2020 年时, 300 只成分里只有约 "
          f"{np.mean(alive_q[:250])*300:.0f} 只还活着")

    # ── 幸存者偏差的收益贡献 ──
    print("\n=== 幸存者偏差的收益贡献 ===")
    idx = pd.read_csv(ROOT / "data/akshare_cn_1d/SH000300.csv",
                      usecols=["date", "close"])
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.set_index("date")["close"]
    bc = idx.reindex(pd.DatetimeIndex(dates)).ffill().to_numpy()
    bench = np.zeros(len(dates))
    bench[1:] = bc[1:] / bc[:-1] - 1.0
    bm = np.prod(1 + bench) ** (TRADING_DAYS / len(bench)) - 1

    # qlib 成分等权 (模拟 qlib 的组合)
    d_q = np.zeros(len(dates))
    d_all = np.zeros(len(dates))
    d_surv = np.zeros(len(dates))     # 只买"活到今天的股票"
    for i in range(1, len(dates)):
        for name, m in (("q", d_q), ("all", d_all), ("s", d_surv)):
            tot, cnt = 0.0, 0
            for s, p1 in rows[i].items():
                p0 = rows[i - 1].get(s)
                if not (p0 and p1 and p0 > 0):
                    continue
                if name == "q" and s not in qlib_set:
                    continue
                if name == "s" and s not in qlib_set:
                    continue
                tot += p1 / p0 - 1.0
                cnt += 1
            if cnt:
                m[i] = tot / cnt

    def cagr(x):
        return float(np.prod(1 + x) ** (TRADING_DAYS / len(x)) - 1)

    res = {
        "沪深300": bm,
        "qlib成分等权(实际可用)": cagr(d_q),
        "全市场等权(含退市)": cagr(d_all),
    }
    for k, v in res.items():
        print(f"  {k:<24} 年化 {v:+.2%}")
    print(f"\n  → qlib 成分等权比全市场等权高 "
          f"{res['qlib成分等权(实际可用)'] - res['全市场等权(含退市)']:+.2%}/年")
    print(f"    这就是幸存者偏差的贡献 (只买活到今天的股票)")

    out = {
        "qlib_csi300_count": len(qlib_set),
        "qlib_has_history_snapshots": False,
        "alive_ratio_mean": float(np.mean(alive_q)),
        "alive_ratio_min": float(np.min(alive_q)),
        "coverage_of_market": float(np.mean(cover_q)),
        "cagr": res,
        "period": f"{dates[0]} ~ {dates[-1]}",
    }
    (ROOT / "reports/pattern_events/survivorship_impact.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print("\n已保存 reports/pattern_events/survivorship_impact.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""扫描板块指数上的 TA-Lib 标准形态 (61 种 CDL*)。

## 为什么单独一个脚本

TA-Lib 是**向量化**的 —— 整段序列一次算完, 61 个形态一起出结果。
而本项目的几何检测器是**逐日回溯**的 (慢 400~900 倍)。

所以 TA-Lib 形态用独立脚本扫, 结果落到独立的 parquet,
再与几何形态的事件表合并供回测使用。

## 关键口径

**状态型 + 边沿触发**: TA-Lib 返回 -100/0/+100 (状态), 持续成立时连续非 0。
必须转成边沿 (False→True) 才算"一个新形态", 否则会在形态持续的每一天建仓。

**无未来函数**: TA-Lib 只用截至当根的 OHLCV。

**成交**: T 日收盘识别 → T+1 开盘买入 (与本项目其它形态口径一致)。

## 输出

`reports/pattern_events/talib_sector_patterns.parquet`
列: symbol, pattern, pattern_cn, direction, signal_date, index, strength,
     edge (是否边沿), fwd_5/10/20/40
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.detectors.talib_std import (  # noqa: E402
    PATTERN_INDEX,
    edge_triggered,
    standard_signals,
    talib_available,
)

SECTOR_DAILY = ROOT / "data" / "sector_index" / "daily.parquet"
OUT = ROOT / "reports" / "pattern_events" / "talib_sector_patterns.parquet"
FEE = 0.0011 + 0.002
HORIZONS = (5, 10, 20, 40)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--min-strength", type=int, default=100,
                    help="TA-Lib 信号强度门槛 (通常 100)")
    args = ap.parse_args()

    if not talib_available():
        print("❌ TA-Lib 不可用 —— 请在项目根 .venv 下运行")
        return 1

    print("读取板块日线 ...")
    df = pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"}).sort(["symbol", "date"])
    print(f"  {df.height} 行 / {df['symbol'].n_unique()} 个板块")

    print("计算前瞻收益 ...")
    df = df.with_columns(*[
        (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1).alias(f"fwd_{h}")
        for h in HORIZONS
    ])

    rows = []
    total_signals = 0
    for sym, g in df.group_by("symbol"):
        # ⚠️ Polars 的 group_by 迭代产出**元组键** —— 直接把 `sym` 当板块代码
        #    写进结果, 会得到 List(String) 类型的 symbol 列 (实测 146 万行全是
        #    `["881101.TI"]` 这种单元素列表)。必须取第一个元素。
        if isinstance(sym, (list, tuple)):
            sym = sym[0]
        o = g["open"].to_numpy()
        h = g["high"].to_numpy()
        l = g["low"].to_numpy()
        c = g["close"].to_numpy()
        dates = g["date"].to_list()
        fwd = {h: g[f"fwd_{h}"].to_numpy() for h in HORIZONS}
        signals = standard_signals(o, h, l, c)
        if not signals:
            continue
        edges = {k: edge_triggered(v) for k, v in signals.items()}
        for key, arr in signals.items():
            name, direction, _fn = PATTERN_INDEX.get(key, (key, "neutral", ""))
            idxs = np.flatnonzero((np.abs(arr) >= args.min_strength) & edges[key])
            total_signals += len(idxs)
            for i in idxs:
                rec = {
                    "symbol": sym,
                    "pattern": key,
                    "pattern_cn": name,
                    "direction": direction,
                    "signal_date": dates[int(i)],
                    "index": int(i),
                    "strength": int(arr[int(i)]),
                    "edge": True,
                }
                for hh in HORIZONS:
                    v = fwd[hh][int(i)]
                    rec[f"fwd_{hh}"] = float(v) if v == v else None
                rows.append(rec)

    out = pl.DataFrame(rows) if rows else pl.DataFrame()
    if out.height:
        print(f"\n=== 扫描结果: {out.height} 个边沿信号 ===\n")
        print("按形态 (Top 15):")
        for r in out.group_by(["pattern_cn", "direction"]).agg(
            pl.len().alias("n"),
            pl.col("fwd_10").mean().alias("m"),
        ).sort("n", descending=True).head(15).iter_rows(named=True):
            print(f"  {r['pattern_cn']:14s} {r['direction']:8s} {r['n']:7d}  10日平均 {r['m']*100:+.3f}%")
        print()
        print("按方向:")
        for r in out.group_by("direction").agg(
            pl.len().alias("n"), pl.col("fwd_10").mean().alias("m")).iter_rows(named=True):
            print(f"  {r['direction']:8s} {r['n']:7d}  10日平均 {r['m']*100:+.3f}%")
    else:
        print("无信号")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)
    print(f"\n已写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

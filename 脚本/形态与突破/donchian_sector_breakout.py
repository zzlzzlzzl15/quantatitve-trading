"""Donchian / 海龟式通道突破 —— 板块级的无延迟突破检测。

## 用户的诊断

> "突破的形态比较难以辨识造成了回撤大以及突破的时间选择错误,
>  不能是均线(因为均线有延迟), 或者是网格突破的"

现有几何形态检测器的问题是**两重的**:

1. **辨识滞后**: 形态要用**枢轴点**确认 (left/right 窗口), 几何形状本身
   早就画完了, 但要等枢轴确认才被检测到;
2. **入场滞后**: 检测到形态后还要等**颈线被突破**, 实测形成日→突破日
   中位间隔: double_bottom **30 天**、cup_handle 10 天、triangle/wedge 1~3 天。

海龟/Donchian 通道突破绕开了这两个问题:
- 不需要"辨识"任何几何形状 —— 突破 N 日最高就是突破;
- 通道线用的是**过去** N 日的最高/最低, 收盘一过就触发, **零延迟**。

## 检测规则 (全部无未来数据)

    做多: close[t] > max(high[t-N .. t-1])      ← Donchian 上轨, 只含过去
    做空: close[t] < min(low[t-M .. t-1])       ← Donchian 下轨
    过滤: N 日动量为负则不做多 (海龟原版的过滤)

入场 T 日收盘确认 → T+1 开盘买入。

## 与现有形态检测器的对比

| | 几何形态颈线突破 | Donchian 通道突破 |
|---|---|---|
| 需要辨识几何形状 | 是 (双底/头肩/杯柄…) | **否** |
| 形态确认滞后 | 有 (枢轴 left/right 窗口) | **无** |
| 入场滞后 | 有 (形成日→突破日中位 30 天) | **无** (突破当天即知) |
| 信号数量 | 少 (板块级 4 万/4 年) | 多 |
| 可解释性 | 需要事后看图 | 一行公式 |

## 输出

`reports/pattern_events/donchian_sector.parquet`
    symbol, date, direction, entry, upper, lower, n_up, n_dn, mom, breakout
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

SECTOR_DAILY = ROOT / "data" / "sector_index" / "daily.parquet"
FEE = 0.0011 + 0.002
HORIZONS = (5, 10, 20, 40)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", type=int, default=55, help="做多通道 N 日 (海龟原版 20/55)")
    ap.add_argument("--dn", type=int, default=20, help="做空通道 M 日")
    ap.add_argument("--mom", type=int, default=60, help="动量过滤窗口 (0=不过滤)")
    ap.add_argument("--vol-mult", type=float, default=0.0,
                    help="放量倍数要求 (0=不要求)")
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/donchian_sector.parquet"))
    args = ap.parse_args()

    t0 = time.time()
    print("加载板块指数 ...", flush=True)
    df = pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"}).sort(
        ["symbol", "date"])

    # 前瞻收益 (T+1 开盘买 → T+1+h 收盘卖)
    df = df.with_columns(*[
        (pl.col("close").shift(-(h + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1)
        .alias(f"fwd_{h}") for h in HORIZONS])

    rows = []
    for sym, g in df.group_by("symbol"):
        c = g["close"].to_numpy().astype(float)
        h_ = g["high"].to_numpy().astype(float)
        l_ = g["low"].to_numpy().astype(float)
        o_ = g["open"].to_numpy().astype(float)
        v_ = g["volume"].to_numpy().astype(float)
        dts = g["date"].to_list()
        n = len(c)
        if n < args.up + args.dn + 60:
            continue
        # Donchian 通道: **不含当日** (shift(1)), 突破判定用**当日收盘**
        up_line = pd_roll_max(h_, args.up)
        dn_line = pd_roll_min(l_, args.dn)
        mom = np.full(n, np.nan)
        if args.mom > 0:
            mom[args.mom:] = c[args.mom:] / c[:-args.mom] - 1.0
        vma = pd_roll_mean(v_, 20)
        for i in range(max(args.up, args.dn) + 1, n):
            # ⚠️ 通道必须用 up_line[i]/dn_line[i] —— pd_roll_max/min 内部已经
            #    shift(1), 即 up_line[i] = 过去 w 根的最高 (**不含当日**)。
            #    若再用 [i-1], 通道会变成过去 w-1 根 (把昨天也排除了),
            #    白白滞后一根 K 线 —— 对"零延迟突破"来说这是实质性错误。
            if not np.isfinite(up_line[i]) or not np.isfinite(dn_line[i]):
                continue
            # 突破: 当日收盘越过**截至昨日**的通道
            brk_up = c[i] > up_line[i]
            brk_dn = c[i] < dn_line[i]
            if not (brk_up or brk_dn):
                continue
            # 动量过滤 (海龟原版: N 日动量为负不做多)
            if brk_up and args.mom > 0 and np.isfinite(mom[i]) and mom[i] < 0:
                continue
            if args.vol_mult > 0 and np.isfinite(vma[i]) and vma[i] > 0:
                if v_[i] < args.vol_mult * vma[i]:
                    continue
            direction = "bullish" if brk_up else "bearish"
            rec = {
                "symbol": sym, "date": dts[i], "direction": direction,
                "close": float(c[i]), "upper": float(up_line[i]),
                "lower": float(dn_line[i]),
                "mom": float(mom[i]) if np.isfinite(mom[i]) else None,
                "breakout": True,
            }
            for h in HORIZONS:
                rec[f"fwd_{h}"] = float(g[f"fwd_{h}"][i]) if g[f"fwd_{h}"][i] == g[f"fwd_{h}"][i] else None
            rows.append(rec)

    out = pl.DataFrame(rows) if rows else pl.DataFrame()
    if out.is_empty():
        print("无信号")
        return 1
    print(f"\nDonchian 突破信号 {out.height} 条 ({time.time()-t0:.0f}s)")
    print("\n按方向:")
    for r in out.group_by("direction").agg([
            pl.len().alias("n"), pl.col("fwd_10").mean().alias("10日均"),
            (pl.col("fwd_10") > 0).mean().alias("胜率")]).iter_rows(named=True):
        print(f"  {r['direction']:<9} n={r['n']:>7} 10日均 {r['10日均']:+.3%} 胜率 {r['胜率']:.1%}")

    out.write_parquet(args.out)
    print(f"\n已保存 {args.out}")
    return 0


# ⚠️ **通道语义必须统一**: out[i] = max(a[i-w : i]) —— 过去 w 根, **不含 a[i]**。
#
# 早先的手写实现是 out[i-1] = max(a[i-w : i]), 也就是 out[j] = max(a[j+1-w : j+1]),
# **包含 a[j]**。那样的话判定必须用 up[i-1] 才不含当日; 一旦改用 up[i] 就把
# 当日最高价算进通道 → 突破几乎永不成立 (实测直接"无信号")。
#
# 现在统一成 pandas 的 rolling().shift(1) 口径, 判定一律用 up[i]/dn[i],
# 与 donchian_stock_study.py 完全一致, 避免两套约定互相踩。
def pd_roll_max(a: np.ndarray, w: int) -> np.ndarray:
    import pandas as pd
    return pd.Series(a).rolling(w, min_periods=w).max().shift(1).to_numpy()


def pd_roll_min(a: np.ndarray, w: int) -> np.ndarray:
    import pandas as pd
    return pd.Series(a).rolling(w, min_periods=w).min().shift(1).to_numpy()


def pd_roll_mean(a: np.ndarray, w: int) -> np.ndarray:
    out = np.full(a.size, np.nan)
    if a.size < w:
        return out
    csum = np.cumsum(np.insert(a, 0, 0.0))
    out[w - 1:] = (csum[w:] - csum[:-w]) / w
    return out


if __name__ == "__main__":
    raise SystemExit(main())

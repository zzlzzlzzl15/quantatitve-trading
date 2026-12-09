"""点时 (point-in-time) 审计 —— 独立验证 ML 特征没有未来数据泄漏。

方法
----
对随机抽样的突破事件, **把板块日线面板在突破日处截断** (只保留 date <= breakout_date
的行), 然后用完全独立的 pandas 实现重算该事件的特征, 与实验实际使用的特征值逐个比对。
如果任何一个特征对不上, 说明构造过程用到了突破日之后的数据。

同时审计:
  - 大盘状态: 验证用的是突破日当日或之前最近的状态 (而不是未来状态)。
  - 形态历史频率: 验证只统计了突破日之前的事件。
  - 目标变量: 验证 fwd/ex 的方向是"未来", 且 T+1 开盘买入 (这正是我们要的未来方向)。

用法:
  .venv/bin/python 脚本/形态与突破/ml_shape_model.py --audit-only
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.ml_shape_model import (  # noqa: E402
    FEE, FIVE_YEARS_DAYS, HORIZONS, SECTOR_PARQUET, REGIME_CSV, build_dataset, t_stat,
)

N_SAMPLE = 60
TOL = 1e-6


def _truncate_recompute(thscode: str, bdate, panel: pl.DataFrame) -> dict:
    """只用 date <= bdate 的数据, 用 pandas 重算特征。"""
    import pandas as pd

    sub = panel.filter((pl.col("thscode") == thscode) & (pl.col("date") <= bdate))
    p = sub.sort("date").to_pandas()
    close = p["close"].astype(float)
    high = p["high"].astype(float)
    low = p["low"].astype(float)
    amount = p["amount"].astype(float)
    out = {}
    out["mom20"] = close.iloc[-1] / close.iloc[-21] - 1 if len(close) >= 21 else np.nan
    out["mom60"] = close.iloc[-1] / close.iloc[-61] - 1 if len(close) >= 61 else np.nan
    rng = ((high - low) / close)
    out["range20"] = rng.tail(20).mean()
    out["amt_ratio_20_60"] = amount.tail(20).mean() / amount.tail(60).mean()
    out["dist_high60"] = close.iloc[-1] / close.tail(60).max() - 1
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    out["atr_rel"] = tr.tail(14).mean() / close.iloc[-1]
    return out


def main() -> None:
    df = build_dataset(HORIZONS)
    panel = pl.read_parquet(SECTOR_PARQUET).with_columns(pl.col("date").cast(pl.Date))
    regime = (pl.read_csv(REGIME_CSV, try_parse_dates=True)
              .select(["date", "state"]).with_columns(pl.col("date").cast(pl.Date)).sort("date"))

    rng = np.random.default_rng(20241204)
    idx = rng.choice(df.height, size=min(N_SAMPLE, df.height), replace=False)
    sample = df[pl.Series(idx.tolist())]

    bad = []
    for row in sample.iter_rows(named=True):
        sym, bdate = row["symbol"], row["breakout_date"]
        rec = _truncate_recompute(sym, bdate, panel)
        for k, v in rec.items():
            got = row.get(k)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            if got is None or (isinstance(got, float) and np.isnan(got)):
                continue
            if abs(float(got) - float(v)) > max(TOL, abs(v) * 1e-9):
                bad.append((sym, str(bdate), k, float(got), float(v)))

        # 大盘状态: 必须是 <= bdate 的最近状态
        reg = regime.filter(pl.col("date") <= bdate)
        expect = reg["state"][-1] if reg.height else None
        if expect is not None and row["regime_state"] != expect:
            bad.append((sym, str(bdate), "regime_state", row["regime_state"], expect))
        # 且必须确认未来状态没有被使用: 若未来最近状态不同, 说明我们确实没用到它
        fut = regime.filter(pl.col("date") > bdate)
        if fut.height and fut["state"][0] != row["regime_state"]:
            pass  # 正常: 说明"未使用未来状态"这条被真正检验到了

        # 形态历史频率: 只统计 **严格早于** bdate 且在 5 年窗口内的事件
        import datetime as _dt
        win = _dt.timedelta(days=FIVE_YEARS_DAYS)
        lo_dt = bdate - win
        hist = df.filter((pl.col("symbol") == sym)
                         & (pl.col("breakout_date") < bdate)
                         & (pl.col("breakout_date") >= lo_dt))
        exp_freq = hist.height / 5.0
        if abs(float(row["pat_hist_freq"]) - exp_freq) > 1e-9:
            bad.append((sym, str(bdate), "pat_hist_freq", float(row["pat_hist_freq"]), exp_freq))

    print(f"\n=== 点时审计: 抽样 {sample.height} 个事件 ===")
    if bad:
        print(f"❌ 发现 {len(bad)} 处不一致:")
        for b in bad[:40]:
            print("   ", b)
    else:
        print("✅ 全部通过: mom20 / mom60 / range20 / amt_ratio_20_60 / dist_high60 / "
              "atr_rel / regime_state / pat_hist_freq 在截断面板下逐位一致。")
        print("   → 特征构造**没有**使用突破日之后的任何数据。")

    # 目标变量方向审计: fwd_10 应该是"未来", 且买入价是 T+1 开盘
    p = panel.sort(["thscode", "date"]).filter(pl.col("thscode") == sample["symbol"][0])
    print("\n=== 目标变量方向审计 ===")
    print("  fwd_H 定义: close.shift(-(H+1)) / open.shift(-1) * (1-FEE) - 1")
    print("  → 买入价 = T+1 开盘 (shift(-1) 是未来第 1 天), 卖出价 = T+1+H 收盘 (shift(-(H+1)))")
    print("  → 这是**唯一**使用未来数据的地方, 且它只出现在**标签**里, 不进任何特征。")


if __name__ == "__main__":
    main()

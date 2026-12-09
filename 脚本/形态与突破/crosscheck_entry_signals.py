"""交叉校验: 本仓自写的 9 种入场信号形态 vs backend/app/indicators/patterns.py。

backend 的实现 (Polars 表达式) 是**权威口径** (它直接喂给因子注册表与
回测矩阵)。stock_talib_signals.py 里的向量化版本是给回测脚本用的独立实现
—— 两者必须**逐根一致**, 否则回测结论不可信。

本脚本在全市场随机抽样的标的上逐根比对, 报告每个形态的:
  - 不一致根数 / 总根数
  - 不一致根的样例 (日期 + 两侧取值)

用法:
  .venv/bin/python 脚本/形态与突破/crosscheck_entry_signals.py --n-symbols 200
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

from quantlab.patterns.stock_talib_signals import entry_signal_flags  # noqa: E402


def _load_backend_patterns():
    """按**文件路径**加载 backend 的权威实现。

    ⚠️ 不能把 backend/ 加进 sys.path —— 那里有个 `脚本/工具/` 包, 会遮蔽
    本仓根目录的 `脚本/工具/` 包 (namespace package 解析取第一个命中)。
    所以改用 importlib 按路径直接加载 `app.indicators.patterns`。
    """
    import importlib.util

    backend = ROOT / "external" / "tick-stock-panel" / "backend"
    app_pkg = backend / "app" / "__init__.py"
    ind_pkg = backend / "app" / "indicators" / "__init__.py"
    mod_path = backend / "app" / "indicators" / "patterns.py"

    for p in (app_pkg, ind_pkg):
        spec = importlib.util.spec_from_file_location(
            p.parent.name, str(p), submodule_search_locations=[str(p.parent)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[p.parent.name] = mod
        spec.loader.exec_module(mod)

    spec = importlib.util.spec_from_file_location("app.indicators.patterns", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["app.indicators.patterns"] = mod
    spec.loader.exec_module(mod)
    return mod

DATA = ROOT / "external" / "tick-stock-panel" / "data" / "kline_daily_enriched"

ENTRY_KEYS = (
    "volume_surge_up", "ma_bull_alignment", "breakout_ma", "platform_breakout",
    "backtrace_ma250", "low_backtrace_increase", "turtle_trade",
    "high_tight_flag", "climax_limitdown",
)


def backend_frame(g: pl.DataFrame) -> pl.DataFrame:
    """用 backend 的权威实现算 9 个形态列 (逐标的单只, 便于对齐)。"""
    mod = _load_backend_patterns()
    build_mid_exprs = mod.build_mid_exprs
    build_pattern_exprs = mod.build_pattern_exprs
    df = g.with_columns(
        pl.col("close").shift(1).over("symbol").alias("prev_close"),
        pl.col("close").rolling_mean(5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10).over("symbol").alias("ma10"),
        pl.col("close").rolling_mean(20).over("symbol").alias("ma20"),
        pl.col("volume").rolling_mean(5).over("symbol").alias("vol_ma5"),
    )
    mids = build_mid_exprs()
    df = df.with_columns([mids[k].alias(k) for k in mids])
    exprs = build_pattern_exprs(amount_available=True)
    return df.with_columns([exprs[k].alias(k) for k in exprs])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-symbols", type=int, default=200)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import glob
    frames = []
    for path in sorted(glob.glob(str(DATA / "date=*" / "part.parquet"))):
        d = path.split("date=")[1].split("/")[0]
        if d < args.start:
            continue
        frames.append(pl.scan_parquet(path).select([
            "symbol", "date", "open", "high", "low", "close",
            "volume", "amount"]).collect())
    df = pl.concat(frames, how="diagonal_relaxed").sort(["symbol", "date"])
    syms = sorted(df["symbol"].unique().to_list())
    rng = np.random.default_rng(args.seed)
    pick = list(rng.choice(syms, size=min(args.n_symbols, len(syms)), replace=False))
    print(f"比对 {len(pick)} 只标的, {df.height} 根 K 线")

    total = {k: 0 for k in ENTRY_KEYS}
    mismatch = {k: 0 for k in ENTRY_KEYS}
    samples: list[str] = []

    for sym in pick:
        g = df.filter(pl.col("symbol") == sym)
        if g.height < 300:
            continue
        o = g["open"].to_numpy().astype(float)
        h = g["high"].to_numpy().astype(float)
        l = g["low"].to_numpy().astype(float)
        c = g["close"].to_numpy().astype(float)
        v = g["volume"].to_numpy().astype(float)
        amt = g["amount"].to_numpy().astype(float)
        mine = entry_signal_flags(o, h, l, c, v, amt)

        ref = backend_frame(g)
        dates = ref["date"].to_list()
        for k in ENTRY_KEYS:
            ref_col = ref[f"pat_{k}"].to_numpy().astype(float) > 0.5
            my_col = mine[k]
            diff = ref_col != my_col
            total[k] += ref_col.size
            mismatch[k] += int(diff.sum())
            if diff.any() and len(samples) < 40:
                idx = np.nonzero(diff)[0][:2]
                for i in idx:
                    samples.append(
                        f"  {sym} {dates[int(i)]} {k}: backend={bool(ref_col[i])} "
                        f"mine={bool(my_col[i])}")

    print(f"\n{'形态':<24} {'不一致':>8} {'总根数':>10} {'不一致率':>10}")
    print("-" * 56)
    worst = 0.0
    for k in ENTRY_KEYS:
        rate = mismatch[k] / max(total[k], 1)
        worst = max(worst, rate)
        flag = " ⚠️" if rate > 1e-6 else ""
        print(f"{k:<24} {mismatch[k]:>8} {total[k]:>10} {rate:>9.5%}{flag}")
    if samples:
        print("\n不一致样例:")
        for s in samples:
            print(s)
    print(f"\n最高不一致率: {worst:.5%}")


if __name__ == "__main__":
    main()

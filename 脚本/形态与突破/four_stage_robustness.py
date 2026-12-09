"""四段式策略的稳健性检验 —— 参数敏感度 + walk-forward + 随机对照。

## 为什么必须做

首轮回测 (`backtest_four_stage.py`) 的结果:
    full: +44.70% (年化 +9.30%), 回撤 -12.41%, 逐年 5/5 为正
    random (同信号日随机选股): -5.70%, 逐年 1/5 为正

看起来很好。但本仓已经踩过 **4 次** "全样本最优 → walk-forward 转负" 的坑
(动量 / 持有期 / 波动阈值 / 个股形态)。所以必须:

1. **参数敏感度**: 止损 / 持有期 / 窗口 / 仓位 改动后结论还在吗?
2. **walk-forward**: 每一年的参数只用该年**之前**的数据选 → 测试年评估
3. **随机对照多种子**: random 组跑多个种子, 看 full 相对它的分位

## 判定标准 (事先声明)

    A. 参数网格里**大多数**组合为正 (不是只有一个最优点)
    B. walk-forward 测试年为正
    C. full 显著优于随机对照 (分位 ≥ 95%)
    D. 去掉表现最好的一年后仍为正

## 输出

`reports/pattern_events/four_stage_param_grid.parquet`
`reports/pattern_events/four_stage_wf.parquet`
`reports/pattern_events/four_stage_random_seeds.parquet`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.backtest_four_stage import (  # noqa: E402
    load_index_breakouts, load_regime, load_sector_breakouts,
    load_stock_breakouts, load_stock_bars, run_backtest, stats,
)

CONS = ROOT / "external" / "tick-stock-panel" / "data" / "sector_constituents" / "part.parquet"
SECTOR_DAILY = ROOT / "data" / "sector_index" / "daily.parquet"
BENCH = ROOT / "data" / "benchmark_index_daily.parquet"


class Ctx:
    """预加载一次数据, 供多组参数复用 (回测最耗 IO 的是读日K)。"""

    def __init__(self, start: date):
        self.regime = load_regime()
        self.idx_bo = load_index_breakouts()
        self.sec_bo = load_sector_breakouts()
        self.stk_bo = load_stock_breakouts()
        cons = pl.read_parquet(CONS)
        self.ticker2sector: dict[str, list[str]] = {}
        self.sector_members: dict[str, set[str]] = {}
        for r in cons.iter_rows(named=True):
            self.ticker2sector.setdefault(r["ticker"], []).append(r["sector"])
            suffix = ".SZ" if r["ticker"][0] in "0123" else (
                ".BJ" if r["ticker"][:2] in ("43", "83", "87", "88", "92") else ".SH")
            self.sector_members.setdefault(r["sector"], set()).add(r["ticker"] + suffix)
        self.sector_bars = (pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"})
                            .with_columns(pl.col("date").cast(pl.Date)))
        self.bars = load_stock_bars(start - timedelta(days=30))
        self.bench = (pl.read_parquet(BENCH).with_columns(pl.col("date").cast(pl.Date))
                      .filter(pl.col("symbol") == "000300.SH")) if BENCH.exists() else None

    def run(self, **kw):
        return run_backtest(self.bars, self.sector_bars, self.idx_bo, self.sec_bo,
                            self.stk_bo, self.regime, self.sector_members,
                            self.ticker2sector, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-10-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--capital", type=float, default=100_000.0)
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20240101)
    ap.add_argument("--skip-grid", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else None
    ctx = Ctx(start)
    print(f"数据就绪 ({time.time()-t0:.0f}s)", flush=True)

    BASE = dict(start=start, end=end, capital=args.capital,
                index_window=0, sector_window=10, stock_window=10,
                top_sectors=3, top_stocks_per_sector=2, max_positions=6,
                hold_days=20, stop_loss=-0.07,
                use_index=True, use_sector=True, use_stock=True, use_exits=True)

    # ══ 1. 参数网格 ══
    grid_rows = []
    if not args.skip_grid:
        print("\n=== 参数网格 ===", flush=True)
        combos = []
        for sl in [-0.05, -0.07, -0.10, -0.15]:
            for hd in [10, 20, 40]:
                for sw in [5, 10, 20]:
                    combos.append({"stop_loss": sl, "hold_days": hd,
                                   "stock_window": sw})
        for i, g in enumerate(combos):
            kw = dict(BASE)
            kw.update(g)
            tr, nav = ctx.run(**kw)
            st = stats(nav, args.capital, ctx.bench, start)
            grid_rows.append({
                "stop_loss": g["stop_loss"], "hold_days": g["hold_days"],
                "stock_window": g["stock_window"],
                "总收益": st.get("总收益", 0.0), "年化": st.get("年化", 0.0),
                "最大回撤": st.get("最大回撤", 0.0), "夏普": st.get("夏普", 0.0),
                "超额": st.get("超额", 0.0), "超额t": st.get("超额t", 0.0),
                "逐年为正": st.get("逐年为正", ""), "交易数": len(tr),
            })
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(combos)} ({time.time()-t0:.0f}s)", flush=True)
        grid = pl.DataFrame(grid_rows)
        pos = int((grid["总收益"] > 0).sum())
        print(f"\n参数网格 {grid.height} 组: 盈利 {pos} 组 "
              f"({pos/grid.height:.0%}), 中位收益 {grid['总收益'].median():+.2%}")
        print("按止损分组:")
        print(grid.group_by("stop_loss").agg([
            pl.len().alias("n"), pl.col("总收益").mean().alias("均值"),
            pl.col("总收益").min().alias("最差"), pl.col("总收益").max().alias("最好"),
        ]).sort("stop_loss"))
        print("按持有期分组:")
        print(grid.group_by("hold_days").agg([
            pl.len().alias("n"), pl.col("总收益").mean().alias("均值"),
        ]).sort("hold_days"))
        grid.write_parquet(
            ROOT / "reports/pattern_events/four_stage_param_grid.parquet")

    # ══ 2. 随机对照 (多种子) ══
    print(f"\n=== 随机对照 (n={args.n_seeds}) ===", flush=True)
    tr_full, nav_full = ctx.run(**BASE)
    st_full = stats(nav_full, args.capital, ctx.bench, start)
    real = st_full.get("总收益", 0.0)
    real_ex = st_full.get("超额", 0.0)
    rnd = []
    for s in range(args.n_seeds):
        kw = dict(BASE)
        kw.update({"random_pick": True, "seed": 1000 + s * 7919})
        tr, nav = ctx.run(**kw)
        st = stats(nav, args.capital, ctx.bench, start)
        rnd.append({"seed": kw["seed"], "总收益": st.get("总收益", 0.0),
                    "超额": st.get("超额", 0.0), "交易数": len(tr)})
    rnd_df = pl.DataFrame(rnd)
    arr = rnd_df["总收益"].to_numpy()
    ex_arr = rnd_df["超额"].to_numpy()
    print(f"  full:  收益 {real:+.2%} 超额 {real_ex:+.2%} "
          f"逐年 {st_full.get('逐年为正')} 交易 {len(tr_full)}")
    print(f"  随机组 (n={args.n_seeds}): 收益均值 {arr.mean():+.2%} ± {arr.std():.2%} "
          f"| 中位 {np.median(arr):+.2%} | 最好 {arr.max():+.2%} 最差 {arr.min():+.2%}")
    print(f"  → 收益分位 {(arr < real).mean():.0%} | 超额分位 {(ex_arr < real_ex).mean():.0%} "
          f"| z = {(real - arr.mean())/arr.std():+.2f} "
          f"| 随机组为正 {int((arr>0).sum())}/{len(arr)}")
    rnd_df.write_parquet(
        ROOT / "reports/pattern_events/four_stage_random_seeds.parquet")

    # ══ 3. walk-forward ══
    print("\n=== walk-forward (训练 2 年选参数 → 测试 1 年) ===", flush=True)
    years = list(range(start.year, (end or date.today()).year + 1))
    wf_rows = []
    if not args.skip_grid:
        grid_all = pl.DataFrame(grid_rows)
    else:
        grid_all = pl.DataFrame(grid_rows) if grid_rows else None
    for k in range(2, len(years)):
        tr_years = years[:k]
        te_year = years[k]
        tr_s, tr_e = date(tr_years[0], 1, 1), date(tr_years[-1], 12, 31)
        te_s, te_e = date(te_year, 1, 1), date(te_year, 12, 31)
        # 训练段选参数 (按训练段总收益)
        best, best_score = None, -9e18
        for g in grid_rows:
            kw = dict(BASE)
            kw.update({"stop_loss": g["stop_loss"], "hold_days": g["hold_days"],
                       "stock_window": g["stock_window"],
                       "start": tr_s, "end": tr_e})
            tr, nav = ctx.run(**kw)
            st = stats(nav, args.capital, ctx.bench, tr_s)
            if st.get("总收益", -9e9) > best_score:
                best_score, best = st.get("总收益", 0.0), g
        # 测试段评估
        kw = dict(BASE)
        kw.update({"stop_loss": best["stop_loss"], "hold_days": best["hold_days"],
                   "stock_window": best["stock_window"], "start": te_s, "end": te_e})
        tr, nav = ctx.run(**kw)
        st = stats(nav, args.capital, ctx.bench, te_s)
        # 同测试段的基准参数
        kw_b = dict(BASE)
        kw_b.update({"start": te_s, "end": te_e})
        tr_b, nav_b = ctx.run(**kw_b)
        st_b = stats(nav_b, args.capital, ctx.bench, te_s)
        wf_rows.append({
            "训练段": f"{tr_years[0]}-{tr_years[-1]}", "测试年": te_year,
            "选中止损": best["stop_loss"], "选中持有": best["hold_days"],
            "选中窗口": best["stock_window"],
            "训练收益": best_score,
            "测试收益": st.get("总收益", 0.0), "测试超额": st.get("超额", 0.0),
            "测试t": st.get("超额t", 0.0), "测试逐年为正": st.get("逐年为正", ""),
            "基准参数测试收益": st_b.get("总收益", 0.0),
        })
        print(f"  {wf_rows[-1]['训练段']} → {te_year}: "
              f"止损={best['stop_loss']} 持有={best['hold_days']}d "
              f"窗口={best['stock_window']} | 测试收益 "
              f"{wf_rows[-1]['测试收益']:+.2%} (基准参数 "
              f"{wf_rows[-1]['基准参数测试收益']:+.2%})", flush=True)

    if wf_rows:
        wf = pl.DataFrame(wf_rows)
        wf.write_parquet(ROOT / "reports/pattern_events/four_stage_wf.parquet")
        print(f"\n=== walk-forward 汇总 ===")
        print(wf.select(["训练段", "测试年", "选中止损", "选中持有", "测试收益",
                         "基准参数测试收益"]))
        pos = int((wf["测试收益"] > 0).sum())
        beat = int((wf["测试收益"] > wf["基准参数测试收益"]).sum())
        print(f"测试年为正: {pos}/{wf.height} | 跑赢基准参数: {beat}/{wf.height}")
        # 去掉最好的一年
        best_i = wf["测试收益"].arg_max()
        rest = wf.filter(pl.col("测试收益") != wf["测试收益"][best_i])
        print(f"去掉最好的一年后: 均值 {rest['测试收益'].mean():+.2%} "
              f"| 为正 {int((rest['测试收益']>0).sum())}/{rest.height}")

    print(f"\n({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

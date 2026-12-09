"""板块轮动策略的 walk-forward 验证 —— 参数选择能不能扛住样本外。

## 为什么必须做

端到端回测的参数扫描结果极其不稳定:

| 配置 | 年化 | 最大回撤 |
|---|---:|---:|
| stop -3%, hold 20 | +7.50% | -46.76% |
| stop -7%, hold 20 | +8.97% | -55.23% |
| **stop -15%, hold 20** | **+21.52%** | -42.39% |
| stop -7%, hold 5 | +0.28% | -48.82% |
| stop -7%, hold 10 | **-7.53%** | -58.98% |
| stop -7%, hold 40 | +4.57% | -55.16% |

年化从 -7.5% 到 +21.5%, 只因为换了止损和持有期 —— **这是过拟合的典型特征**。

本脚本做真正的 walk-forward:
    每年: 用**该年之前**的数据选参数 → 在该年评估
    参数选择的过程完全不看测试年

## 判定标准 (事先声明)

    A. 测试年超额为正的比例 ≥ 60%
    B. 测试年超额的 t 统计 ≥ 2 (相对基准)
    C. **优于随机选板块的对照组** —— 这是最关键的一条
    D. 去掉表现最好的一年后仍为正

## 输出

`reports/pattern_events/sector_rotation_wf.parquet`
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

from quantlab.patterns.backtest_sector_rotation import (  # noqa: E402
    load_stock_bars, BENCH, CONS, IDX_BO, REGIME, SECTOR_DAILY, SEC_BO,
)


def build_windows(regime_map, idx_bo, sec_bo, cons, sector_bars, bars,
                  start, end):
    """构造回测所需的全部索引 (只做一次, 供多组参数复用)。"""
    ticker2sector = {}
    sector_members = {}
    for r in cons.iter_rows(named=True):
        t = r["ticker"]
        suf = ".SZ" if t[0] in "0123" else (
            ".BJ" if t[:2] in ("43", "83", "87", "88", "92") else ".SH")
        full = t + suf
        ticker2sector.setdefault(full, []).append(r["sector"])
        sector_members.setdefault(r["sector"], []).append(full)

    def by_date(df):
        out = {}
        for r in df.iter_rows(named=True):
            out.setdefault(r["breakout_date"], []).append(r)
        return out

    sec_by_date = by_date(sec_bo.filter(pl.col("direction") == "bottom"))
    idx_by_date = by_date(idx_bo.filter(pl.col("direction") == "bottom"))

    sec_groups = {}
    for key, g in sector_bars.sort(["symbol", "date"]).group_by("symbol"):
        s = key[0] if isinstance(key, tuple) else key
        sec_groups[s] = g

    import pandas as pd
    stock_groups, stock_mom, stock_vol, stock_amt = {}, {}, {}, {}
    for key, g in bars.group_by("symbol"):
        sym = key[0] if isinstance(key, tuple) else key
        stock_groups[sym] = g
        c = g["close"].to_numpy().astype(float)
        mom = np.full(c.size, np.nan)
        if c.size > 20:
            mom[20:] = c[20:] / c[:-20] - 1.0
        r = np.zeros(c.size)
        r[1:] = np.diff(np.log(np.maximum(c, 1e-9)))
        vol = pd.Series(r).rolling(20, min_periods=10).std(ddof=1).to_numpy() * np.sqrt(252)
        amt = pd.Series(g["amount"].to_numpy().astype(float)).rolling(
            20, min_periods=10).mean().to_numpy()
        dts = g["date"].to_list()
        stock_mom[sym] = dict(zip(dts, mom))
        stock_vol[sym] = dict(zip(dts, vol))
        stock_amt[sym] = dict(zip(dts, amt))

    return dict(ticker2sector=ticker2sector, sector_members=sector_members,
                sec_by_date=sec_by_date, idx_by_date=idx_by_date,
                sec_groups=sec_groups, stock_groups=stock_groups,
                stock_mom=stock_mom, stock_vol=stock_vol, stock_amt=stock_amt)


def run_bt(ctx, days, capital, cfg, state_ok_fn, random_sectors=False,
           random_stocks=False, seed=20240101):
    """跑一次组合回测, 返回 (nav 数组, 逐年收益 dict, 交易数)。"""
    rng = np.random.default_rng(seed)
    sector_hits, sector_score = {}, {}
    cash = capital
    positions = {}
    trades = 0
    navs = []
    annual = {}

    def sector_rank(sec, day):
        g = ctx["sec_groups"].get(sec)
        if g is None:
            return None
        r = g.filter(pl.col("date") <= day)
        if r.height < 21:
            return None
        c = r["close"].to_list()
        if c[-1] is None or c[-21] is None or c[-21] <= 0:
            return None
        return c[-1] / c[-21] - 1.0

    for di, day in enumerate(days):
        st_prev = ctx["state_map"].get(days[di - 1]) if di > 0 else None
        state_ok = state_ok_fn(st_prev)

        # 出场: 大盘转坏 → 全清; 止损; 到期
        for sym in list(positions.keys()):
            p = positions[sym]
            g = ctx["stock_groups"].get(sym)
            if g is None:
                continue
            r = g.filter(pl.col("date") == day)
            if not r.height:
                continue
            row = r.row(0, named=True)
            px = None
            if row["low"] is not None and row["low"] <= p["stop"]:
                px = p["stop"]
            elif day >= p["max_exit"]:
                px = row["close"]
            if px is None:
                continue
            cash += px * p["sh"] * (1 - 0.0013)
            trades += 1
            del positions[sym]

        # 登记板块
        # ⚠️ **必须在突破日 T 当天登记, 且 T+1 买入** ——
        #    事件研究的 fwd_10 就是从突破日 T 的次日开盘算的。
        #    若用 ±W 窗口扫描, 会在突破日之前就买入 (价格里没有突破的信息),
        #    或在突破日之后才买 (收益已经走掉) —— 两种都会让回测与事件研究脱节。
        #    实测: 用窗口扫描时 2024 年亏 -22.9%, 而事件研究说 +6.6%。
        if state_ok:
            for ev in ctx["sec_by_date"].get(day, ()):
                sec = ev["symbol"]
                if sec in sector_hits:
                    continue
                # 大盘共振: 突破日 ±W 内任一指数也有突破
                di_idx = di
                hit = any(ctx["idx_by_date"].get(days[k2])
                          for k2 in range(max(0, di_idx - cfg["window"]),
                                          min(len(days), di_idx + cfg["window"] + 1)))
                if not hit and not cfg["no_mkt_resonance"]:
                    continue
                sc = sector_rank(sec, day)
                if sc is None:
                    continue
                sector_hits[sec] = day
                sector_score[sec] = sc
        for s in [x for x, d0 in sector_hits.items()
                  if (day - d0).days > cfg["window"] * 2 + 2]:
            sector_hits.pop(s, None)
            sector_score.pop(s, None)

        # 选板块 + 选股
        if di + 1 < len(days) and state_ok and len(positions) < cfg["max_positions"]:
            cands = [(s, sector_score[s]) for s in sector_hits
                     if s in ctx["sector_members"]]
            if cands:
                if random_sectors:
                    k = min(cfg["top_sectors"], len(cands))
                    pick = rng.choice(len(cands), size=k, replace=False)
                    cands = [cands[i] for i in pick]
                else:
                    cands.sort(key=lambda x: x[1], reverse=True)
                    cands = cands[:cfg["top_sectors"]]
                picks = []
                for sec, _ in cands:
                    scored = []
                    for m in ctx["sector_members"].get(sec, []):
                        if m in positions:
                            continue
                        amt = ctx["stock_amt"].get(m, {}).get(day)
                        mom = ctx["stock_mom"].get(m, {}).get(day)
                        vol = ctx["stock_vol"].get(m, {}).get(day)
                        if amt is None or amt < cfg["min_amount20"]:
                            continue
                        if mom is None or mom != mom:
                            continue
                        if cfg["rank_by"] == "momentum":
                            sc = mom
                        elif cfg["rank_by"] == "lowvol":
                            sc = -(vol if vol == vol else 9e9)
                        else:
                            sc = mom / (vol if vol and vol == vol and vol > 0 else 1.0)
                        scored.append((m, sc))
                    if random_stocks and scored:
                        pick = rng.choice(len(scored), size=min(
                            cfg["top_stocks"], len(scored)), replace=False)
                        scored = [scored[i] for i in pick]
                    else:
                        scored.sort(key=lambda x: x[1], reverse=True)
                        scored = scored[:cfg["top_stocks"]]
                    picks.extend((m, sec) for m, _ in scored)

                nxt = days[di + 1]
                equity = cash + sum(p["entry"] * p["sh"] for p in positions.values())
                for sym, sec in picks:
                    if len(positions) >= cfg["max_positions"]:
                        break
                    if sym in positions:
                        continue
                    g = ctx["stock_groups"].get(sym)
                    r = g.filter(pl.col("date") == nxt) if g is not None else None
                    if r is None or not r.height:
                        continue
                    row = r.row(0, named=True)
                    px = row["open"]
                    if px is None or px <= 0:
                        continue
                    target = min(equity * cfg["max_weight"], cash)
                    if target <= 0:
                        continue
                    sh = int(target / (px * 1.0008))
                    if sh <= 0:
                        continue
                    cash -= sh * px * 1.0008
                    positions[sym] = {
                        "entry": px, "sh": sh, "sector": sec,
                        "stop": px * (1 + cfg["stop_loss"]),
                        "max_exit": nxt + timedelta(days=int(cfg["hold_days"] * 1.5) + 3)}

        mkt = 0.0
        for sym, p in positions.items():
            g = ctx["stock_groups"].get(sym)
            px = p["entry"]
            if g is not None:
                r = g.filter(pl.col("date") == day)
                if r.height and r["close"][0]:
                    px = r["close"][0]
            mkt += px * p["sh"]
        navs.append(cash + mkt)
        annual.setdefault(day.year, []).append(cash + mkt)

    # 收尾
    if days:
        last = days[-1]
        for sym, p in list(positions.items()):
            g = ctx["stock_groups"].get(sym)
            r = g.filter(pl.col("date") == last) if g is not None else None
            px = r["close"][0] if (r is not None and r.height and r["close"][0]) else p["entry"]
            cash += px * p["sh"] * (1 - 0.0013)
            trades += 1
            positions.pop(sym, None)
        navs.append(cash)
        annual.setdefault(last.year, []).append(cash)

    nav_arr = np.array(navs, dtype=float)
    yr_ret = {}
    for y, vals in annual.items():
        if len(vals) >= 2:
            yr_ret[y] = vals[-1] / vals[0] - 1
    return nav_arr, yr_ret, trades


def metrics(nav: np.ndarray, bench: np.ndarray | None, years: float) -> dict:
    rets = np.diff(nav) / nav[:-1]
    rets = rets[np.isfinite(rets)]
    ann = (nav[-1] / nav[0]) ** (1 / years) - 1
    sd = rets.std(ddof=1) if len(rets) > 2 else 0.0
    sharpe = rets.mean() / sd * np.sqrt(252) if sd > 0 else 0.0
    dd = float((nav / np.maximum.accumulate(nav) - 1).min())
    ex = None
    if bench is not None and len(bench) == len(nav):
        b = bench / bench[0]
        s = nav / nav[0]
        ex = float(s[-1] / b[-1] - 1)
        d = np.diff(s / b)
        d = d[np.isfinite(d)]
        ex_t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 2 and d.std(ddof=1) > 0 else 0.0
    else:
        ex_t = 0.0
    return {"年化": float(ann), "夏普": float(sharpe), "最大回撤": dd,
            "超额": ex, "超额t": ex_t, "总收益": float(nav[-1] / nav[0] - 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-10-01")
    ap.add_argument("--capital", type=float, default=100_000.0)
    ap.add_argument("--min-train", type=int, default=1,
                    help="训练段至少几年")
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/sector_rotation_wf.parquet"))
    args = ap.parse_args()
    t0 = time.time()

    start = date.fromisoformat(args.start)
    reg = pl.read_csv(REGIME, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))
    state_map = dict(zip(reg["date"].to_list(), reg["state"].to_list()))
    idx_bo = pl.read_parquet(IDX_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    sec_bo = pl.read_parquet(SEC_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    cons = pl.read_parquet(CONS)
    sector_bars = (pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"})
                    .with_columns(pl.col("date").cast(pl.Date)))
    bars = load_stock_bars(start - timedelta(days=400))
    days = sorted(d for d in bars["date"].unique().to_list() if d >= start)
    print(f"交易日 {len(days)} ({days[0]} ~ {days[-1]})", flush=True)

    ctx = build_windows(state_map, idx_bo, sec_bo, cons, sector_bars, bars,
                        start, None)
    ctx["state_map"] = state_map
    print(f"索引就绪 ({time.time()-t0:.0f}s)", flush=True)

    bench_df = (pl.read_parquet(BENCH).with_columns(pl.col("date").cast(pl.Date))
                .filter(pl.col("symbol") == "000300.SH"))
    bmap = dict(zip(bench_df["date"].to_list(),
                    bench_df["close"].to_numpy().astype(float)))

    # ── 参数网格 ──
    grid = []
    for stop in (-0.05, -0.07, -0.12, -0.20):
        for hold in (10, 20, 40):
            for rank in ("momentum", "combined", "lowvol"):
                for ts in (2, 3):
                    for mp in (4, 6):
                        grid.append({
                            "window": 5, "stop_loss": stop, "hold_days": hold,
                            "rank_by": rank, "top_sectors": ts, "top_stocks": 3,
                            "max_positions": mp, "max_weight": 0.25,
                            "min_amount20": 5e7, "no_mkt_resonance": False})
    print(f"参数网格 {len(grid)} 组", flush=True)

    state_ok = lambda st: st in ("S2_缩量见底", "S3_准备反弹")

    # ── walk-forward ──
    years = sorted({d.year for d in days})
    rows = []
    for k in range(args.min_train, len(years)):
        tr_years = years[:k]
        te_year = years[k]
        tr_days = [d for d in days if d.year in tr_years]
        te_days = [d for d in days if d.year == te_year]
        if len(tr_days) < 100 or len(te_days) < 50:
            continue

        # 训练段: 选参数
        best, best_score = None, -9e18
        for cfg in grid:
            nav, _, _ = run_bt(ctx, tr_days, args.capital, cfg, state_ok)
            if len(nav) < 30:
                continue
            yrs = (tr_days[-1] - tr_days[0]).days / 365.0
            m = metrics(nav, None, max(yrs, 0.1))
            # 选择准则: 年化 (不用夏普, 避免选到低波动的小样本)
            if m["年化"] > best_score:
                best_score, best = m["年化"], cfg
        if best is None:
            continue

        # 测试段
        nav, yr, tr_n = run_bt(ctx, te_days, args.capital, best, state_ok)
        bser = np.array([bmap.get(d, np.nan) for d in te_days])
        # 基准与净值长度可能差 1 (收尾多一个点) → 先对齐长度
        n = min(len(nav), len(bser))
        nav_a, bser_a = nav[:n], bser[:n]
        # 再对齐到基准有效的区间 (基准数据可能比个股少最后几天)
        ok = np.isfinite(bser_a)
        if ok.sum() > 5:
            first = int(np.argmax(ok))
            nav_a, bser_a = nav_a[first:], bser_a[first:]
        yrs = (te_days[-1] - te_days[0]).days / 365.0
        m = metrics(nav_a, bser_a, max(yrs, 0.05))
        # 对照: 随机板块
        nav_r, yr_r, _ = run_bt(ctx, te_days, args.capital, best, state_ok,
                                random_sectors=True, seed=777)
        nav_ra = nav_r[:len(bser_a)]
        m_r = metrics(nav_ra, bser_a, max(yrs, 0.05))
        rows.append({
            "测试年": te_year, "训练段": f"{tr_years[0]}-{tr_years[-1]}",
            "选中stop": best["stop_loss"], "选中hold": best["hold_days"],
            "选中rank": best["rank_by"], "选中板块数": best["top_sectors"],
            "选中持仓数": best["max_positions"],
            "训练年化": best_score,
            "测试年化": m["年化"], "测试超额": m["超额"], "测试超额t": m["超额t"],
            "测试回撤": m["最大回撤"], "测试夏普": m["夏普"],
            "随机板块年化": m_r["年化"], "随机板块超额": m_r["超额"],
            # ⚠️ 逐年字典的键要转成字符串 —— Polars 的 DataFrame 构造不接受 int 键
            "逐年": {str(y): float(v) for y, v in yr.items()},
        })
        ex = m["超额"] if m["超额"] is not None else float("nan")
        exr = m_r["超额"] if m_r["超额"] is not None else float("nan")
        print(f"  {tr_years[0]}-{tr_years[-1]} → {te_year}: "
              f"stop={best['stop_loss']} hold={best['hold_days']} "
              f"rank={best['rank_by']} | 测试年化 {m['年化']:+.2%} "
              f"超额 {ex:+.2%} (t={m['超额t']:+.2f}) | "
              f"随机板块 {m_r['年化']:+.2%} 超额 {exr:+.2%} | "
              f"回撤 {m['最大回撤']:+.2%}", flush=True)

    if not rows:
        print("无有效结果")
        return 1
    res = pl.DataFrame(rows)
    res.write_parquet(args.out)

    print(f"\n=== walk-forward 汇总 ===")
    pos = int((res["测试超额"] > 0).sum())
    print(f"  A. 测试年超额为正: {pos}/{res.height}")
    print(f"  B. 超额 t: {res['测试超额t'].to_list()}")
    beat = int((res["测试超额"] > res["随机板块超额"]).sum())
    print(f"  C. 优于随机板块: {beat}/{res.height}")
    best_i = int(np.argmax(res["测试年化"].to_list()))
    rest = res.filter(pl.col("测试年化") != res["测试年化"][best_i])
    print(f"  D. 去掉最好的一年后: 均值 {rest['测试年化'].mean():+.2%} | "
          f"为正 {int((rest['测试年化']>0).sum())}/{rest.height}")
    print(f"\n已保存 {args.out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

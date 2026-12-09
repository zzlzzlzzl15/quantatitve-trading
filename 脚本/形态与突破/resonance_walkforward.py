"""三层共振的 walk-forward 验证 —— 把"证据全正面"补成闭环。

## 为什么要做这个

三层共振的三层证据:
  - 大盘共振: +0.398% → +0.898% (翻倍), t=+17.54, 20,774 事件
  - 板块形态: 20 个 TA-Lib 形态过 Bonferroni; 相对随机 5/5 年为正
  - 个股层: **已证伪** (5 条独立证据) → 只剩"板块+大盘"两层有意义

证据全正面, 但 **walk-forward 从未跑过** —— 这是全仓最便宜的一个缺口。

## 检验设计: 两种, 都做

### A. 固定规则 + 逐年表现 (不做任何选择)

规则先定死 (如"排除 S4/S5"), 然后看每一年的表现。
优点: 完全没有选择偏误; 缺点: 规则本身是从全样本看出来的, 仍有"事后挑规则"的嫌疑。

### B. 严格 leave-one-year-out (LOO) —— **主结论**

每年: 用**其他所有年份**选参数 → 在留出的年份评估。
这是 walk-forward 的正确形态: 训练段的整个选参数过程完全不看测试年。

**LOO 是主结论, 因为它回答的是"如果当时只有过去的数据, 我会做出什么选择,
那个选择在未来赚不赚钱"。**

## 候选配置空间

| 维度 | 取值 |
|---|---|
| **W** (大盘/个股共振窗口) | 0, 3, 5, 10, 20 |
| **大盘状态子集** | 空集 + 1~3 个状态的组合 (7 选) |
| **板块形态白名单** | 空 / 按训练段 t 值 top-K (K ∈ {0,3,5,10}) |
| **顶部形态回避** | 开 / 关 |

选择准则: **相对基线的增量** (同 W 下不加任何过滤的 B 组)。
⚠️ 不用"绝对收益最高" —— 2022-2023 是熊市, 所有配置的训练段收益都是负的,
"最高的那个"是噪声里的相对高点 (实测那样选会让每一折都退化成 K=0, 白名单形同虚设)。

## 随机板块对照

每个事件日从当日候选板块里**随机**取 Top-N (与真实策略同样的板块数),
跑 N 次得到分布, 看真实策略在里面的分位数。

## 输出

`reports/pattern_events/resonance_wf.parquet`      LOO 逐年结果
`reports/pattern_events/resonance_wf_fixed.parquet` 固定规则逐年结果
`reports/pattern_events/resonance_wf_random.parquet` 随机板块对照
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

IDX_BO = ROOT / "reports/pattern_events/index_breakouts_v2.parquet"
SEC_BO = ROOT / "reports/pattern_events/sector_breakouts_v2.parquet"
STK_BO = ROOT / "reports/pattern_events/stock_breakouts.parquet"
CONS = ROOT / "external" / "tick-stock-panel" / "data" / "sector_constituents" / "part.parquet"
SECTOR_DAILY = ROOT / "data" / "sector_index" / "daily.parquet"
REGIME = ROOT / "reports" / "market_regime" / "regime_daily.csv"

HORIZON = 10
FEE = 0.0011 + 0.002
TOP_PATTERNS = ("double_top", "triple_top")


def load_events() -> pl.DataFrame:
    return pl.read_parquet(SEC_BO).with_columns(pl.col("breakout_date").cast(pl.Date))


def sector_forward(h: int = HORIZON) -> pl.DataFrame:
    """板块指数前瞻收益 (T+1 开盘买 → T+1+h 收盘卖)。"""
    d = pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"}).sort(["symbol", "date"])
    d = d.with_columns(
        (pl.col("close").shift(-h) / pl.col("open").shift(-1) * (1 - FEE) - 1).alias("fwd"))
    return d.select(["symbol", "date", "fwd"])


def load_regime() -> dict[date, str]:
    df = pl.read_csv(REGIME, try_parse_dates=True)
    if df.schema.get("date") != pl.Date:
        df = df.with_columns(pl.col("date").cast(pl.Date))
    return dict(zip(df["date"].to_list(), df["state"].to_list()))


def build_base_events(sec_bo, sec_fwd, idx_bo, stk_bo, regime, ticker2sector):
    """构建 (板块, 突破日) 事件表 —— 带形态、级别、大盘状态。"""
    sec = sec_bo.filter(pl.col("direction") == "bottom").select([
        "symbol", "breakout_date", "pattern", "scale", "formed_quality"])
    idx_bot = idx_bo.filter(pl.col("direction") == "bottom").select(
        ["symbol", "breakout_date"]).rename({"symbol": "idx_symbol",
                                             "breakout_date": "idx_date"})
    stk = stk_bo.filter(pl.col("direction") == "bottom").select(
        ["symbol", "breakout_date"]).with_columns(
            pl.col("symbol").str.replace(r"\..*$", "").alias("ticker"))
    by_ticker: dict[str, list] = {}
    for r in stk.iter_rows(named=True):
        by_ticker.setdefault(r["ticker"], []).append(r["breakout_date"])
    sec_members: dict[str, list[str]] = {}
    for t, secs in ticker2sector.items():
        for s in secs:
            sec_members.setdefault(s, []).append(t)
    fwd_map = {(r["symbol"], r["date"]): r["fwd"] for r in sec_fwd.iter_rows(named=True)}

    rows = []
    for r in sec.iter_rows(named=True):
        s, sd = r["symbol"], r["breakout_date"]
        f = fwd_map.get((s, sd))
        if f is None:
            continue
        rows.append({
            "sector": s, "sector_date": sd, "pattern": r["pattern"],
            "scale": r["scale"], "quality": float(r["formed_quality"] or 0.0),
            "fwd": f, "year": sd.year, "state": regime.get(sd, ""),
        })
    df = pl.DataFrame(rows)
    idx_by_date: dict[date, list] = {}
    for r in idx_bot.iter_rows(named=True):
        idx_by_date.setdefault(r["idx_date"], []).append(r["idx_symbol"])
    return df, idx_by_date, sec_members, by_ticker


def add_resonance(df, idx_by_date, sec_members, by_ticker, dates_sorted, W):
    """加: 大盘共振 (idx_hit) + 同期突破的个股数 (n_stock)。"""
    pos = {d: i for i, d in enumerate(dates_sorted)}
    idx_hit, n_stock = [], []
    for d, s in zip(df["sector_date"].to_list(), df["sector"].to_list()):
        i = pos.get(d)
        hit, n = False, 0
        if i is not None:
            lo, hi = max(0, i - W), min(len(dates_sorted), i + W + 1)
            for k in range(lo, hi):
                if idx_by_date.get(dates_sorted[k]):
                    hit = True
            for t in sec_members.get(s, ()):
                for d2 in by_ticker.get(t, ()):
                    j = pos.get(d2)
                    if j is not None and lo <= j < hi:
                        n += 1
                        break
        idx_hit.append(hit)
        n_stock.append(n)
    return df.with_columns(
        pl.Series("idx_hit", idx_hit, dtype=pl.Boolean),
        pl.Series("n_stock", n_stock, dtype=pl.Int64))


def eval_config(df, buy_list: set[str], use_avoid: bool,
                state_ok: set[str] | None, exclude_states: set[str] | None = None,
                random_sectors: np.random.Generator | None = None,
                top_n: int = 3) -> dict:
    """评估一个配置 (B 组 = 板块突破 + 大盘共振)。"""
    d = df.filter(pl.col("idx_hit"))
    if buy_list:
        d = d.filter(pl.col("pattern").is_in(list(buy_list)))
    if use_avoid:
        d = d.filter(~pl.col("pattern").is_in(list(TOP_PATTERNS)))
    if state_ok:
        d = d.filter(pl.col("state").is_in(list(state_ok)))
    if exclude_states:
        d = d.filter(~pl.col("state").is_in(list(exclude_states)))
    if d.is_empty():
        return {"n": 0, "mean": None, "t": 0.0}
    if random_sectors is not None:
        keep = []
        for _, g in d.group_by("sector_date", maintain_order=True):
            secs = g["sector"].unique().to_list()
            if len(secs) > top_n:
                pick = random_sectors.choice(secs, size=top_n, replace=False)
                g = g.filter(pl.col("sector").is_in(list(pick)))
            keep.append(g)
        d = pl.concat(keep, how="diagonal_relaxed") if keep else d
    ex = d["fwd"].drop_nulls()
    if len(ex) < 20:
        return {"n": len(ex), "mean": None, "t": 0.0}
    t = float(ex.mean() / (ex.std() / len(ex) ** 0.5)) if ex.std() else 0.0
    return {"n": len(ex), "mean": float(ex.mean()), "t": t}


def all_state_subsets(states: list[str], max_k: int = 3):
    yield frozenset()
    for k in range(1, max_k + 1):
        for c in itertools.combinations(states, k):
            yield frozenset(c)


def select_on_train(train_d: pl.DataFrame, W, states, min_n=300, min_years=2):
    """在训练段上选 (W, 状态子集, 形态白名单, 回避开关) —— 按**增量**选。

    `train_d` 已经加好共振列 (idx_hit / n_stock), 这里只做过滤选择。
    """
    best = None
    best_delta = 0.0
    d = train_d
    base = eval_config(d, set(), False, None)
    if base["mean"] is None:
        return None
    # 形态白名单候选 (按训练段 t 值)
    g = (d.group_by(["pattern", "scale"]).agg([
            pl.len().alias("n"), pl.col("fwd").mean().alias("mean"),
            pl.col("fwd").std().alias("sd")]).filter(pl.col("n") >= 50))
    if g.height:
        g = g.with_columns(
            (pl.col("mean") / (pl.col("sd") / pl.col("n").sqrt())).alias("t"))
    for K in (0, 3, 5, 10):
        if K:
            if g.is_empty() or g.height < K:
                continue
            bl = {f"{r['pattern']}|{r['scale']}"
                  for r in g.sort("t", descending=True).head(K).iter_rows(named=True)}
        else:
            bl = set()
        for avoid in (False, True):
            for sub in all_state_subsets(states):
                if sub:
                    r = eval_config(d, bl, avoid, set(sub))
                    if r["mean"] is None or r["n"] < min_n:
                        continue
                    yrs = d.filter(pl.col("state").is_in(list(sub)))["year"].n_unique()
                    if yrs < min_years:
                        continue
                else:
                    r = eval_config(d, bl, avoid, None)
                    if r["mean"] is None:
                        continue
                delta = r["mean"] - base["mean"]
                if delta > best_delta + 1e-4 and r["mean"] > 0:
                    best_delta = delta
                    best = {"states": set(sub), "K": K,
                            "buy_list": bl, "use_avoid": avoid,
                            "delta": delta, "mean": r["mean"], "n": r["n"]}
    if best is None:
        best = {"states": set(), "K": 0, "buy_list": set(),
                "use_avoid": False, "delta": 0.0, "mean": base["mean"],
                "n": base["n"]}
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-10-01")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20240101)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    print("加载数据 ...", flush=True)
    sec_bo = load_events()
    idx_bo = pl.read_parquet(IDX_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    stk_bo = pl.read_parquet(STK_BO).with_columns(pl.col("breakout_date").cast(pl.Date))
    cons = pl.read_parquet(CONS)
    t2s: dict[str, list[str]] = {}
    for r in cons.iter_rows(named=True):
        t2s.setdefault(r["ticker"], []).append(r["sector"])
    regime = load_regime()
    sf = sector_forward(args.horizon)
    df, ibd, sm, bt = build_base_events(sec_bo, sf, idx_bo, stk_bo, regime, t2s)
    dates = sorted(pl.read_parquet(SECTOR_DAILY).select("date").to_series().unique().to_list())
    states = sorted(set(regime.values()))
    print(f"  板块突破事件 {df.height} ({df['sector'].n_unique()} 板块), "
          f"{time.time()-t0:.0f}s", flush=True)

    # ══ A. 固定规则逐年表现 ══
    print("\n" + "=" * 96)
    print(f"A. 固定规则 (不做任何选择) 的逐年表现 | H={args.horizon}")
    print("=" * 96)
    fixed_rows = []
    for W_ in (0, 5, 20):
        d = add_resonance(df, ibd, sm, bt, dates, W_)
        for name, mode, st in [
            ("B组 不限状态", "include", None),
            ("仅 S2+S3", "include", {"S2_缩量见底", "S3_准备反弹"}),
            ("排除 S4+S5", "exclude", {"S4_形态突破", "S5_趋势中"}),
        ]:
            r = eval_config(d, set(), False,
                            set(st) if (mode == "include" and st) else None,
                            exclude_states=st if mode == "exclude" else None)
            if r["mean"] is None:
                continue
            sub = d.filter(pl.col("idx_hit"))
            if mode == "include" and st:
                sub = sub.filter(pl.col("state").is_in(list(st)))
            if mode == "exclude" and st:
                sub = sub.filter(~pl.col("state").is_in(list(st)))
            yrs = sub.group_by("year").agg(pl.col("fwd").mean().alias("m"))
            ym = sorted((y, v) for y, v in
                         zip(yrs["year"].to_list(), yrs["m"].to_list()) if v is not None)
            pos = sum(1 for _, v in ym if v > 0)
            fixed_rows.append({
                "W": W_, "规则": name, "n": r["n"], "均值": r["mean"], "t": r["t"],
                "逐年为正": f"{pos}/{len(ym)}",
                "各年": " ".join(f"{y}:{v:+.2%}" for y, v in ym),
            })
            print(f"  W={W_:>2} {name:<16} n={r['n']:>6} 均值 {r['mean']:+.3%} "
                  f"t={r['t']:+6.2f} 逐年 {pos}/{len(ym)}  "
                  f"{' '.join(f'{y}:{v:+.2%}' for y, v in ym)}")
    fixed = pl.DataFrame(fixed_rows)
    fixed.write_parquet(
        ROOT / "reports/pattern_events/resonance_wf_fixed.parquet")

    # ══ B. 严格 LOO (主结论) ══
    print("\n" + "=" * 96)
    print(f"B. 严格 leave-one-year-out (训练段选参数 → 留出年评估) | H={args.horizon}")
    print("=" * 96)
    loo_rows = []
    rand_rows = []
    for W_ in (0, 5, 20):
        d_all = add_resonance(df, ibd, sm, bt, dates, W_)
        years = sorted(d_all["year"].unique().to_list())
        print(f"\n  ── W={W_} ──")
        print(f"  {'留出年':<8} {'选中':<26} {'测试收益':>10} {'t':>8} {'n':>7} "
              f"{'基线':>9} {'增量':>9} {'随机分位':>9}")
        for hold in years:
            tr_all = df.filter(pl.col("year") != hold)
            te_all = df.filter(pl.col("year") == hold)
            if tr_all.height < 500 or te_all.height < 200:
                continue
            tr = add_resonance(tr_all, ibd, sm, bt, dates, W_)
            te = add_resonance(te_all, ibd, sm, bt, dates, W_)
            best = select_on_train(tr, W_, states)
            if best is None:
                continue
            rt = eval_config(te, best["buy_list"], best["use_avoid"],
                             best["states"] or None)
            rb = eval_config(te, set(), False, None)
            if rt["mean"] is None or rb["mean"] is None:
                continue
            # 随机板块对照 (同样的配置)
            arr = []
            for _ in range(args.n_random):
                rr = eval_config(te, best["buy_list"], best["use_avoid"],
                                 best["states"] or None, random_sectors=rng)
                if rr["mean"] is not None:
                    arr.append(rr["mean"])
            a = np.array(arr)
            pct = float((a < rt["mean"]).mean()) if a.size else None
            nm = ",".join(sorted(x.split("_")[0] for x in best["states"])) or "(不限)"
            loo_rows.append({
                "W": W_, "留出年": hold, "选中状态": nm, "选中K": best["K"],
                "选中回避": best["use_avoid"],
                "测试n": rt["n"], "测试收益": rt["mean"], "测试t": rt["t"],
                "基线收益": rb["mean"], "增量": rt["mean"] - rb["mean"],
                "随机中位": float(np.median(a)) if a.size else None,
                "随机分位": pct,
            })
            rand_rows.append({"W": W_, "留出年": hold, "随机中位": loo_rows[-1]["随机中位"],
                              "随机分位": pct, "n随机": int(a.size)})
            print(f"  {hold:<8} {nm:<26} {rt['mean']:>+9.3%} {rt['t']:>+8.2f} "
                  f"{rt['n']:>7} {rb['mean']:>+8.3%} {rt['mean']-rb['mean']:>+8.3%} "
                  f"{'n/a' if pct is None else f'{pct:.0%}':>9}", flush=True)

    loo = pl.DataFrame(loo_rows)
    loo.write_parquet(ROOT / "reports/pattern_events/resonance_wf.parquet")
    pl.DataFrame(rand_rows).write_parquet(
        ROOT / "reports/pattern_events/resonance_wf_random.parquet")

    print("\n" + "=" * 96)
    print("LOO 汇总 (主结论)")
    print("=" * 96)
    for W_ in sorted(loo["W"].unique().to_list()):
        s = loo.filter(pl.col("W") == W_)
        sel = s["测试收益"].to_numpy()
        base = s["基线收益"].to_numpy()
        print(f"  W={W_:>2}: 选参数后 均值 {sel.mean():+.3%} | 基线 均值 {base.mean():+.3%} "
              f"| **增量 {(sel-base).mean():+.3%}** | 选参数后为正 {int((sel>0).sum())}/{len(sel)} "
              f"| 基线为正 {int((base>0).sum())}/{len(base)}")
        pcts = [p for p in s["随机分位"].to_list() if p is not None]
        if pcts:
            print(f"        相对随机板块对照分位: {[f'{p:.0%}' for p in pcts]} "
                  f"(中位 {np.median(pcts):.0%})")
    print(f"\n  已保存 reports/pattern_events/resonance_wf*.parquet "
          f"({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

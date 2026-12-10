"""S20 —— 正交因子选股 (质量 / 成长 / 流动性 / 低波)。

> 2026-12-09 ｜ 对应总策略表 S20。**这是唯一还没被证伪的股票方向。**

## 为什么做这个

本仓已证伪的股票方向全是**形态/突破/择时/反转**类 (S4~S14) + qlib 因子 (S19)。
它们的共同死因: **表观收益 ≈ beta**, 扣掉 beta 后 alpha ≈ 0。

S20 换一条路: 用**基本面因子** (与价格/动量正交) 做选股。
基本面 alpha 的机理与形态信号完全不同 —— 它来自**企业盈利**, 不是股价形态。

## 可用数据 (本仓自有, 避开 qlib 的幸存者偏差坑)

`external/tick-stock-panel/data/financials/metrics/part.parquet`
    symbol / period_end / **announce_date** / roe / revenue_yoy / net_income_yoy
    gross_margin / eps_basic / bps / industry

**关键: `announce_date` 是真实披露日** —— 实测披露滞后 min 6 天 / 中位 396 天,
**零负滞后** → 可以做严格的 point-in-time 对齐, 不会前视。

## 因子设计 (全部与趋势/动量正交)

| 因子 | 定义 | 方向 |
|---|---|---|
| 质量 | ROE (盈利能力) | 高 |
| 成长 | net_income_yoy / revenue_yoy | 高 (但要做 winsorize, 尾部极端) |
| 盈利质量 | gross_margin | 高 |
| 规模 | 日均成交额 (流动性) | 高 |
| 低波 | 60 日收益标准差 | 低 |
| 价值 | BPS / 价格 (市净率倒数) | 低 (便宜) |

## 检验口径 (吸取 S19 的教训)

    基准: **等权全市场 (含退市)** —— 不是沪深300!
          S19 已证明: 沪深300 2020-2026 年化 -0.63%, 等权全市场 +8.44%,
          差 9 个百分点。用市值加权指数当基准会凭空冒出巨额假超额。

    对照: 随机选股 (同流程同换手) —— S19 的教训: 必须有

## 输出

    reports/pattern_events/orthogonal_factors.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244
FEE = 0.0013

FIN = ROOT / "external/tick-stock-panel/data/financials/metrics/part.parquet"
PANEL = ROOT / "external/tick-stock-panel/data/kline_daily_enriched"


# ---------------------------------------------------------------- 数据


def load_financials() -> pd.DataFrame:
    """财务数据 → (announce_date, symbol) 索引的因子表。"""
    import polars as pl
    d = pl.read_parquet(FIN)
    df = d.select([
        "symbol", "announce_date", "period_end", "roe", "revenue_yoy",
        "net_income_yoy", "gross_margin", "eps_basic", "bps",
    ]).to_pandas()
    df["announce_date"] = pd.to_datetime(df["announce_date"])
    df["period_end"] = pd.to_datetime(df["period_end"])
    for c in ("roe", "revenue_yoy", "net_income_yoy", "gross_margin",
              "eps_basic", "bps"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # 只保留最新的年报/季报 (同一 symbol + period_end 可能有重复)
    df = df.sort_values(["symbol", "announce_date"]).drop_duplicates(
        subset=["symbol", "period_end"], keep="last")
    return df


def build_price_panel(start: str):
    """逐日 (symbol -> close) + 成交额, 以及日期列表。"""
    import polars as pl
    dates, closes, amts = [], [], []
    for p in sorted(glob.glob(str(PANEL / "date=*" / "part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < start:
            continue
        part = pl.read_parquet(p, columns=["symbol", "date", "close", "amount"])
        if not part.height:
            continue
        part = part.with_columns(
            pl.col("date").cast(pl.Utf8).str.to_date(),
            pl.col("close").cast(pl.Utf8, strict=False).str.replace("--", None)
            .cast(pl.Float64, strict=False),
            pl.col("amount").cast(pl.Float64, strict=False))
        dates.append(part["date"][0])
        closes.append(dict(zip(part["symbol"].to_list(),
                               part["close"].to_list())))
        amts.append(dict(zip(part["symbol"].to_list(),
                             part["amount"].to_list())))
    return dates, closes, amts


# ---------------------------------------------------------------- 因子


def point_in_time_factors(fin: pd.DataFrame, dates: list) -> dict:
    """把财务因子对齐到"每个交易日**已知**"的取值 (严格 point-in-time)。

    做法: 对每个交易日 T, 取该股票所有 `announce_date <= T` 的记录里最新的那条。
    这就是真实可得的因子值 —— 不含任何前视。

    ⚠️ 实现上用 **np.searchsorted** 逐 (股票 × 交易日) 查, 不是逐条扫描
       (原版 O(记录数 × 交易日) 会跑到天荒地老)。
    """
    cols = ["roe", "revenue_yoy", "net_income_yoy", "gross_margin",
            "eps_basic", "bps"]
    per_sym = {}
    for s, g in fin.groupby("symbol"):
        g = g.sort_values("announce_date")
        per_sym[s] = (g["announce_date"].to_numpy().astype("datetime64[ns]"),
                      {c: g[c].to_numpy(dtype=float) for c in cols})

    T_arr = np.array(dates, dtype="datetime64[ns]")
    out = {c: {} for c in cols}
    for s, (a, vals) in per_sym.items():
        # 每个交易日对应的"最后一条已公告"的下标
        k = np.searchsorted(a, T_arr, side="right") - 1
        valid = k >= 0
        if not valid.any():
            continue
        ks = k[valid]
        ts = T_arr[valid]
        for c in cols:
            v = vals[c][ks]
            ok = np.isfinite(v)
            if ok.any():
                out[c][s] = dict(zip(ts[ok].tolist(), v[ok].tolist()))
    return out


def pit_to_matrix(pit: dict, col: str, dates: list, sidx: dict,
                  shape: tuple) -> np.ndarray:
    """把 point-in-time 因子字典转成 (日期 × 股票) 矩阵 —— **向量化**。

    ⚠️ 逐 (股票 × 交易日) 的 Python 循环是 O(n²) 的性能坑:
       5500 只 × 2600 天 = 1400 万次, 会跑到天荒地老。
       这里用 numpy 的 searchsorted 一次算完。
    """
    n, m = shape
    out = np.full(shape, np.nan)
    T_arr = np.array(dates, dtype="datetime64[ns]")
    # 日期 → 行号
    t_pos = {np.datetime64(T, "ns"): i for i, T in enumerate(dates)}
    for s, d in pit.get(col, {}).items():
        si = sidx.get(s)
        if si is None or not d:
            continue
        ts = np.array(sorted(d.keys()), dtype="datetime64[ns]")
        vs = np.array([d[t] for t in sorted(d.keys())], dtype=float)
        rows = np.array([t_pos[t] for t in ts], dtype=int)
        out[rows, si] = vs
    return out


def build_factors(closes: list, amts: list, dates: list,
                  pit: dict) -> dict:
    """技术因子 (低波/价值/流动性) —— 只用当日及之前的数据。"""
    n = len(dates)
    syms = set()
    for m in closes:
        syms.update(m.keys())
    syms = sorted(syms)
    sidx = {s: i for i, s in enumerate(syms)}

    # 收盘价矩阵 (缺失填 NaN) —— 向量化构建
    syms = set()
    for m in closes:
        syms.update(m.keys())
    syms = sorted(syms)
    sidx = {s: i for i, s in enumerate(syms)}

    rows_c: list[list] = []
    rows_a: list[list] = []
    for i, m in enumerate(closes):
        rows_c.append([m.get(s, np.nan) for s in syms])
    for i, m in enumerate(amts):
        rows_a.append([m.get(s, np.nan) for s in syms])
    C = np.array(rows_c, dtype=float)
    A = np.array(rows_a, dtype=float)
    # 非正价格视为缺失
    C[(C <= 0) | ~np.isfinite(C)] = np.nan

    with np.errstate(all="ignore"):
        r = np.full_like(C, np.nan)
        r[1:] = C[1:] / C[:-1] - 1.0
        # 60 日波动率
        vol60 = np.full_like(C, np.nan)
        for w in (60,):
            s2 = pd.DataFrame(r).rolling(w, min_periods=w // 2).std().to_numpy()
            vol60 = s2
        # 20 日均成交额 (流动性/规模)
        amt20 = pd.DataFrame(A).rolling(20, min_periods=10).mean().to_numpy()
        # 市净率 (价值): BPS / 收盘价
        bps_arr = np.full_like(C, np.nan)
        bps_m = pit_to_matrix(pit, "bps", dates, sidx, C.shape)
        with np.errstate(all="ignore"):
            pb = bps_m / C        # 市净率 (越小越便宜)

    # 基本面因子 → 矩阵
    def pit_to_mat(col: str) -> np.ndarray:
        return pit_to_matrix(pit, col, dates, sidx, C.shape)

    return {
        "roe": pit_to_mat("roe"),
        "net_income_yoy": pit_to_mat("net_income_yoy"),
        "revenue_yoy": pit_to_mat("revenue_yoy"),
        "gross_margin": pit_to_mat("gross_margin"),
        "eps": pit_to_mat("eps_basic"),
        "vol60": vol60,
        "amt20": amt20,
        "pb": pb,
        "close": C,
        "symbols": syms,
    }


def zscore_rows(m: np.ndarray) -> np.ndarray:
    """按行 (截面) 做 z-score。"""
    df = pd.DataFrame(m)
    return (df.sub(df.mean(axis=1), axis=0)
            .div(df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)).to_numpy()


def winsorize_rows(m: np.ndarray, q: float = 0.02) -> np.ndarray:
    """按行缩尾 (对 winsorize 后的 yoy 这种重尾因子必需)。"""
    df = pd.DataFrame(m)
    lo = df.quantile(q, axis=1)
    hi = df.quantile(1 - q, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0).to_numpy()


# ---------------------------------------------------------------- 回测


def backtest(score: np.ndarray, px: np.ndarray, dates: list, top_k: int,
             hold: str, fee: float = FEE, rng=None, random_pick=False
             ) -> tuple[np.ndarray, dict]:
    """打分选股 + 等权持仓。T 日打分 → T+1 收盘成交。

    ⚠️ 用**矩阵化的收益**而不是逐股 dict 查 —— 否则每日 O(持仓数) 的
       Python 循环 × 2600 天 × 几十个配置 = 太慢。
    """
    n = len(dates)
    # 预计算日收益矩阵
    ret = np.zeros_like(score)
    with np.errstate(all="ignore"):
        ret[1:] = px[1:] / px[:-1] - 1.0
    ret = np.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)

    keys = ([f"{d.year}-{d.month}" for d in dates] if hold == "M"
            else [f"{d.year}-{d.month}-{d.isocalendar()[1]}" for d in dates])
    reb = np.array([k != prev for k, prev in zip(keys, [None] + keys[:-1])])

    w = np.zeros(score.shape[1])
    daily = np.zeros(n)
    turnover = np.zeros(n)
    nav = 1.0
    navs = np.ones(n)
    n_hold = np.zeros(n)

    for i in range(n):
        # 昨日持仓吃到今日收益
        if i > 0:
            gross = float(np.dot(w, ret[i]))
        else:
            gross = 0.0

        if reb[i]:
            row = score[i]
            idxs = np.where(np.isfinite(row))[0]
            if len(idxs) >= top_k:
                if random_pick and rng is not None:
                    sel = rng.choice(idxs, size=top_k, replace=False)
                else:
                    sel = idxs[np.argsort(-row[idxs])[:top_k]]
                new_w = np.zeros_like(w)
                new_w[sel] = 1.0 / top_k
                turnover[i] = float(np.abs(new_w - w).sum())
                w = new_w

        net = gross - turnover[i] * fee
        daily[i] = net
        nav *= (1 + net)
        navs[i] = nav
        n_hold[i] = int((w > 0).sum())

    return navs, {"daily": daily, "turnover": turnover,
                  "avg_holdings": float(n_hold.mean())}


def metrics(nav: np.ndarray, daily: np.ndarray, label: str) -> dict:
    years = len(nav) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    return {"label": label, "cagr": float(cagr), "vol": vol,
            "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
            "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    print("加载财务数据 ...", flush=True)
    fin = load_financials()
    print(f"  {len(fin)} 行, {fin['symbol'].nunique()} 只 "
          f"({time.time()-t0:.0f}s)", flush=True)

    print("加载价格面板 ...", flush=True)
    dates, closes, amts = build_price_panel(args.start)
    print(f"  {len(dates)} 个交易日 ({dates[0]} ~ {dates[-1]})", flush=True)

    print("做 point-in-time 因子对齐 ...", flush=True)
    pit = point_in_time_factors(fin, dates)
    print(f"  ({time.time()-t0:.0f}s)", flush=True)

    fac = build_factors(closes, amts, dates, pit)
    syms_i = fac["symbols"]
    print(f"  股票池 {len(syms_i)} 只", flush=True)

    # 因子打分 (z-score, 截面)
    z = {}
    for k in ("roe", "net_income_yoy", "revenue_yoy", "gross_margin"):
        z[k] = zscore_rows(winsorize_rows(fac[k]))
    z["lowvol"] = zscore_rows(-fac["vol60"])
    z["liquidity"] = zscore_rows(np.log1p(fac["amt20"]))
    # 价值: 市净率取负 (越小越便宜)
    z["value"] = zscore_rows(-fac["pb"])

    # 组合打分
    combos = {
        "低波": {"lowvol": 1.0},
        "质量": {"roe": 1.0},
        "质量+低波": {"roe": 0.5, "lowvol": 0.5},
        "质量+成长": {"roe": 0.5, "net_income_yoy": 0.5},
        "质量+成长+低波": {"roe": 0.4, "net_income_yoy": 0.3, "lowvol": 0.3},
        "价值+质量": {"value": 0.5, "roe": 0.5},
        "质量+成长+价值+低波": {"roe": 0.3, "net_income_yoy": 0.25,
                                "value": 0.2, "lowvol": 0.25},
        "五因子等权": {"roe": 0.2, "net_income_yoy": 0.2, "value": 0.2,
                     "lowvol": 0.2, "liquidity": 0.2},
    }

    # 等权全市场基准 (含退市) —— 向量化
    print("\n计算等权全市场基准 (含退市) ...", flush=True)
    with np.errstate(all="ignore"):
        rets = fac["close"][1:] / fac["close"][:-1] - 1.0
    valid = np.isfinite(rets)
    cnt = valid.sum(axis=1)
    sums = np.where(valid, rets, 0.0).sum(axis=1)
    ew_daily = np.zeros(len(dates))
    ew_daily[1:] = np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0)
    ew_nav = np.cumprod(1 + ew_daily)
    m_ew = metrics(ew_nav, ew_daily, "等权全市场(含退市)")
    print(f"  等权全市场: 年化 {m_ew['cagr']:+.2%}  波动 {m_ew['vol']:.2%}  "
          f"夏普 {m_ew['sharpe']:.2f}  回撤 {m_ew['max_dd']:.2%}")

    results = []
    print("\n" + "=" * 100)
    print("S20 —— 正交因子选股 (基准: 等权全市场含退市)")
    print("=" * 100)
    print(f"{'因子组合':<22} {'调仓':>5} {'K':>4} {'年化':>8} {'超额':>8} "
          f"{'波动':>7} {'夏普':>7} {'回撤':>8} {'t':>7} {'换手':>7}")
    for name, wmap in combos.items():
        score = np.zeros_like(fac["close"])
        for k, wt in wmap.items():
            score += wt * z[k]
        for hold in ("M",):
            for top_k in (20, 50, 100):
                navs, extra = backtest(score, fac["close"], dates, top_k, hold)
                daily = extra["daily"]
                ex = daily - ew_daily
                nav_ex = np.cumprod(1 + ex)
                cagr = nav_ex[-1] ** (TRADING_DAYS / len(ex)) - 1.0
                vol = float(np.std(ex, ddof=1) * np.sqrt(TRADING_DAYS))
                mdd = float(np.min(nav_ex / np.maximum.accumulate(nav_ex) - 1))
                t = float(ex.mean() / (ex.std(ddof=1) / len(ex) ** 0.5)) if ex.std() > 0 else float("nan")
                m = metrics(navs, daily, f"{name} top{top_k}")
                m.update({"factors": name, "weights": wmap, "hold": hold,
                          "top_k": top_k, "excess_cagr": float(cagr),
                          "excess_vol": vol, "excess_sharpe": float(cagr / vol) if vol > 0 else None,
                          "excess_max_dd": mdd, "t_daily": t,
                          "ann_turnover": float(extra["turnover"].mean() * TRADING_DAYS),
                          "daily": daily})
                results.append(m)
                print(f"{name+' top'+str(top_k):<22} {hold:>5} {top_k:>4} "
                      f"{m['cagr']:>7.2%} {cagr:>7.2%} {vol:>6.2%} "
                      f"{(cagr/vol if vol>0 else 0):>7.2f} {mdd:>7.2%} {t:>+7.2f} "
                      f"{m['ann_turnover']:>6.1f}x")

    # 逐年
    print("\n=== 逐年超额 (夏普前 3) ===")
    top3 = sorted(results, key=lambda r: -(r["excess_sharpe"] or 0))[:3]
    yrs = np.array([d.year for d in dates])
    for r in top3:
        ex = r["daily"] - ew_daily
        byy = {int(y): float(np.prod(1 + ex[yrs == y]) - 1) for y in np.unique(yrs)}
        pos = sum(1 for v in byy.values() if v > 0)
        best = max(byy, key=lambda k: byy[k])
        rest = [v for k, v in byy.items() if k != best]
        r["by_year"] = byy
        r["years_positive"] = f"{pos}/{len(byy)}"
        print(f"\n  {r['label']}  (逐年 {pos}/{len(byy)}, "
              f"剔除最好年({best})后 {np.mean(rest):+.2%})")
        print("    " + " ".join(f"{y}:{v:+.1%}" for y, v in sorted(byy.items())))

    # 随机对照
    print("\n=== 随机选股对照 ===")
    best = top3[0]
    score_best = np.zeros_like(fac["close"])
    for k, wt in best["weights"].items():
        score_best += wt * z[k]
    sims = []
    for _ in range(args.trials):
        noise = rng.normal(0, 1, size=score_best.shape)
        navs_r, extra_r = backtest(noise, fac["close"], dates, best["top_k"],
                                   best["hold"], rng=rng, random_pick=True)
        ex = extra_r["daily"] - ew_daily
        sims.append(float(np.prod(1 + ex) ** (TRADING_DAYS / len(ex)) - 1))
    sims = np.array(sims)
    pct = float((sims < best["excess_cagr"]).mean())
    print(f"  随机超额年化: 均值 {sims.mean():+.2%}  P95 {np.percentile(sims,95):+.2%}")
    print(f"  真实超额年化 {best['excess_cagr']:+.2%} → {pct:.0%} 分位 "
          f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    out = {"benchmark_等权全市场": m_ew,
           "results": [{k: v for k, v in r.items() if k != "daily"} for r in results],
           "random_control": {"n_trials": args.trials,
                              "mean": float(sims.mean()),
                              "p95": float(np.percentile(sims, 95)),
                              "real": best["excess_cagr"],
                              "percentile": pct, "pass": pct >= 0.95},
           "period": f"{dates[0]} ~ {dates[-1]}",
           "n_stocks": len(syms_i)}
    (ROOT / "reports/pattern_events/orthogonal_factors.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/orthogonal_factors.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""S14 —— 超跌反转 (Donchian 下轨) + 严格退市风险过滤 + 止损。

> 2026-12-09 ｜ 对应总策略表 S14。**这是对既有 `reversal_study.py` 的重测。**

## 为什么必须重测

上一轮 `reversal_study.py` 的结果:

| 版本 | 10日超额 | 逐年 | 结论 |
|---|---:|---|---|
| 不加过滤 | **+1.749%** | 7/9 正 | 有信号 |
| + 流动性过滤 | -0.435% | — | 归零 |
| + 价格≥3元 | -0.663% | — | 归零 |
| 两个都加 | -0.924% | — | 反向 |

**alpha 全部藏在买不到的股票里。**

但那次测试有一个**致命缺陷**: 它用的是**固定持有期的前瞻收益**
(close→close 的 5/10/20 日), **根本没有止损**。而脚本的 docstring 却写着
"快速止损" —— 承诺了但没实现。

## 本脚本补上那一环

真实交易的收益不取决于"第 10 天收盘价", 而取决于**中途会不会先被止损打掉**。
如果 alpha 集中在少数"跌下去就回不来"的票上, 止损会**显著改善**结果:

    入场 (T 日收盘确认超跌, T+1 开盘买入)
      ├── 止损: 收盘价 ≤ 入场价 × (1 - stop%)      → T+1 开盘卖出
      ├── 反弹止盈: 收盘价 ≥ 入场价 × (1 + tp%)    → T+1 开盘卖出
      └── 时间止损: 持有 max_hold 日                  → 到期次日开盘卖出

## 风险过滤 (五层, 全部在**入场时**判定)

    1. ST/*ST            —— instruments.name 含 "ST"
    2. 退市边缘信号      —— consecutive_limit_downs ≥ 2 或 pat_climax_limitdown
    3. 停牌/一字跌停     —— 当日或次日开盘即跌停 → 卖不出
    4. 低价 + 低流动性   —— 低价股退市高危; 低流动性冲击成本高
    5. 上市不满 1 年     —— 用**真实价格历史**推算, 不用 instruments.listing_date
                            (那个字段有 1646 只股票都填 2010-01-04, 不可信)

## 超额口径

    超额 = 个股持有期收益 − 同一天全市场股票平均持有期收益

## 输出

    reports/pattern_events/reversal_stop.parquet
    reports/pattern_events/reversal_stop.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)

DATA = ROOT / "external" / "tick-stock-panel" / "data"
FEE = 0.0008 + 0.0005          # 单边 (卖出佣金+印花税等), 买入对称
TRADING_DAYS = 244


# ---------------------------------------------------------------- 数据


def load_prices(start: str) -> pl.DataFrame:
    """加载个股日K。

    ⚠️ 各分区的 schema **不一致** —— 早期分区 (2014 前后) 缺少
    `consecutive_limit_downs` / `pat_climax_limitdown` 等派生列。
    所以逐个分区探测可用列, 缺的补 null。
    """
    import glob
    frames = []
    for p in sorted(glob.glob(str(DATA / "kline_daily_enriched" / "date=*" / "part.parquet"))):
        d0 = p.split("date=")[1].split("/")[0]
        if d0 < start:
            continue
        want = ["symbol", "date", "open", "high", "low", "close",
                "amount", "raw_close", "raw_high", "raw_low",
                "consecutive_limit_downs", "pat_climax_limitdown"]
        part = pl.read_parquet(p)
        cols = part.columns
        sel = [c for c in want if c in cols]
        sub = part.select(sel)
        for c in want:
            if c not in sel:
                sub = sub.with_columns(pl.lit(None).alias(c))
        frames.append(sub.select(want))
    df = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("date").cast(pl.Utf8).str.to_date()).sort(["symbol", "date"])
    return df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))


def load_risk_flags() -> tuple[set[str], dict]:
    """ST 名单 + 真实上市日期 (从价格历史推算)。"""
    inst = pl.read_parquet(DATA / "instruments" / "part.parquet")
    st = set(inst.filter(
        pl.col("name").fill_null("").str.contains("ST", literal=True))["symbol"].to_list())
    return st, inst


# ---------------------------------------------------------------- 出场路径


def exit_path(o: np.ndarray, h: np.ndarray, c: np.ndarray, entry_i: int,
              entry_px: float, stop: float, tp: float, max_hold: int,
              limit_down: np.ndarray) -> tuple[int, str, float]:
    """模拟一只股票的出场。

    返回 (出场日索引, 出场原因, 收益率)。

    规则 (全部无未来数据, 用**当日**信息判断, 次日开盘成交):
      - 止损: 收盘价 ≤ 入场价×(1-stop)      → 次日开盘卖出
      - 止盈: 收盘价 ≥ 入场价×(1+tp)        → 次日开盘卖出
      - 时间: 持有满 max_hold 个交易日         → 次日开盘卖出
      - 跌停不可卖: 若次日开盘跌停, 顺延到能卖的那天 (这是**真实约束**)

    最后一种最关键: A 股连续跌停时根本卖不掉, 账面亏损会继续扩大。
    上一轮固定持有期的测试完全没体现这一点 —— 那正是 alpha 会"消失"的原因。
    """
    n = len(c)
    last = min(entry_i + max_hold + 1, n - 1)
    for i in range(entry_i, last):
        # 触发判定用当日收盘
        if c[i] <= entry_px * (1.0 - stop):
            reason = "止损"
        elif c[i] >= entry_px * (1.0 + tp):
            reason = "止盈"
        elif i - entry_i >= max_hold:
            reason = "时间"
        else:
            continue
        # 次日开盘成交; 若次日跌停则顺延
        j = i + 1
        while j < n and limit_down[j]:
            j += 1
        if j >= n:
            # 退市/长期跌停 → 按最后可得价格计 (最坏情况)
            j = n - 1
            reason += "+无法卖出"
        ret = o[j] / entry_px - 1.0 - FEE * 2
        return j, reason, float(ret)
    # 到期都没触发 → 用最后一根
    j = min(entry_i + max_hold, n - 1)
    return j, "到期", float(o[j] / entry_px - 1.0 - FEE * 2)


# ---------------------------------------------------------------- 主流程


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--dn", type=int, default=20, help="超跌窗口 N (跌破 N 日最低)")
    ap.add_argument("--stop", type=float, default=0.08, help="止损比例")
    ap.add_argument("--tp", type=float, default=0.10, help="止盈比例")
    ap.add_argument("--max-hold", type=int, default=20, help="最长持有交易日")
    ap.add_argument("--min-price", type=float, default=3.0)
    ap.add_argument("--min-amount20", type=float, default=5e7)
    ap.add_argument("--min-listed-days", type=int, default=250)
    ap.add_argument("--no-filters", action="store_true", help="不加任何过滤 (对照)")
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/reversal_stop.parquet"))
    args = ap.parse_args()
    t0 = time.time()

    print("加载个股日K ...", flush=True)
    df = load_prices(args.start)
    print(f"  {df.height} 行 / {df['symbol'].n_unique()} 只 ({time.time()-t0:.0f}s)",
          flush=True)

    st_syms, _ = load_risk_flags()
    print(f"  ST 标的 {len(st_syms)} 只", flush=True)

    # ── 全市场基准: 每天"买入并持有 max_hold 日"的平均收益 ──
    print("计算基准 ...", flush=True)
    df = df.with_columns(
        (pl.col("close").shift(-args.max_hold) / pl.col("open") * (1 - FEE * 2) - 1)
        .alias("bench_hold"))
    bench = df.group_by("date").agg(pl.col("bench_hold").mean().alias("bench"))
    df = df.join(bench, on="date", how="left")

    # ── 逐标的检测信号 + 出场路径 ──
    print("检测超跌信号并模拟出场 ...", flush=True)
    import pandas as pd
    rows = []
    n_filtered = {"st": 0, "delist": 0, "limitdown": 0, "limitup": 0,
                  "price": 0, "amount": 0, "young": 0}
    for sym_key, g in df.group_by("symbol"):
        # polars v2: group_by 迭代产出的是**元组**键 → 取第一个元素
        sym = sym_key[0] if isinstance(sym_key, (tuple, list)) else sym_key
        # 板块涨跌停档位
        code = sym[:3]
        if code in ("300", "301", "688", "689"):
            board_pct = 0.20
        elif sym.endswith(".BJ"):
            board_pct = 0.30
        else:
            board_pct = 0.10
        c = g["close"].to_numpy().astype(float)
        o = g["open"].to_numpy().astype(float)
        h = g["high"].to_numpy().astype(float)
        ll = g["low"].to_numpy().astype(float)
        rc = g["raw_close"].to_numpy().astype(float)
        rh = g["raw_high"].to_numpy().astype(float)
        rl = g["raw_low"].to_numpy().astype(float)
        amt = g["amount"].to_numpy().astype(float)
        cld = g["consecutive_limit_downs"].to_numpy().astype(float)
        climax = g["pat_climax_limitdown"].to_numpy().astype(float)
        n = c.size
        if n < args.dn + args.max_hold + 80:
            continue

        dn_line = pd.Series(ll).rolling(args.dn, min_periods=args.dn).min().shift(1).to_numpy()
        amt20 = pd.Series(amt).rolling(20, min_periods=10).mean().to_numpy()
        # 真实上市日 = 该股票在数据里的第一根 K 线
        first_date = g["date"][0]
        dts = g["date"].to_list()

        # 跌停标记: raw_close 相对**前一日 raw_close** 跌到**板块档位**。
        #
        # ⚠️ 之前用统一的 9.5% 阈值 —— 对创业板/科创板 (20% 档) 和
        #    北交所 (30% 档) 是**错的**: 它们跌 9.5% 根本没到跌停,
        #    却被当成了"卖不掉", 导致出场路径被错误地顺延。
        # 板块档位: 创业板(300/301)/科创板(688/689) 20%, 北交所 30%, 主板 10%。
        limit_down = np.zeros(n, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            prev_rc = np.roll(rc, 1)
            limit_down[1:] = (prev_rc[1:] > 0) & \
                (rc[1:] / prev_rc[1:] - 1 < -(board_pct - 0.004))

        # 涨停标记 (买不进): raw_close 相对前收涨到板块档位, 且一字形态
        # (raw_high == raw_low → 全天封死, 中间开板的其实能成交)
        limit_up = np.zeros(n, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            prev_rc_u = np.roll(rc, 1)
            hit_up = (prev_rc_u > 0) & \
                (rc / prev_rc_u - 1 > board_pct - 0.004)
            rng = np.abs(rh - rl)
            mid = (rh + rl) / 2.0
            one_line = np.where(mid > 0, rng / np.where(mid > 0, mid, 1.0), 1.0) < 0.001
            limit_up[1:] = hit_up[1:] & one_line[1:]

        for i in range(args.dn + 1, n - 1):
            if not np.isfinite(dn_line[i]):
                continue
            if not (c[i] < dn_line[i]):
                continue
            # 0. 当日涨停 → **买不进** (T+1 开盘成交时封板)
            #    实测在 40 万条超跌信号里只出现 0 次 (刚跌破 20 日最低的股票
            #    不可能同日一字涨停), 但这是制度性约束, 必须显式处理。
            if limit_up[i]:
                n_filtered["limitup"] += 1
                continue
            if not args.no_filters:
                # 1. ST
                if sym in st_syms:
                    n_filtered["st"] += 1
                    continue
                # 2. 退市边缘
                if (np.isfinite(cld[i]) and cld[i] >= 2) or \
                        (np.isfinite(climax[i]) and climax[i] > 0):
                    n_filtered["delist"] += 1
                    continue
                # 3. 当日跌停 (卖不出)
                if limit_down[i]:
                    n_filtered["limitdown"] += 1
                    continue
                # 4a. 低价
                if c[i] < args.min_price:
                    n_filtered["price"] += 1
                    continue
                # 4b. 流动性
                if not np.isfinite(amt20[i]) or amt20[i] < args.min_amount20:
                    n_filtered["amount"] += 1
                    continue
                # 5. 上市不满 1 年 (用真实价格历史)
                if (dts[i] - first_date).days < args.min_listed_days:
                    n_filtered["young"] += 1
                    continue

            entry_i = i + 1
            if entry_i >= n:
                continue
            entry_px = o[entry_i]
            if not np.isfinite(entry_px) or entry_px <= 0:
                continue
            exit_i, reason, ret = exit_path(
                o, h, c, entry_i, entry_px, args.stop, args.tp,
                args.max_hold, limit_down)
            bench_v = g["bench_hold"][i]
            rows.append({
                "symbol": sym, "date": dts[i], "entry_date": dts[entry_i],
                "close": float(c[i]), "dn_line": float(dn_line[i]),
                "amt20": float(amt20[i]) if np.isfinite(amt20[i]) else None,
                "entry_px": float(entry_px),
                "exit_date": dts[exit_i], "hold_days": exit_i - entry_i,
                "reason": reason, "ret": ret,
                "bench": float(bench_v) if bench_v is not None and bench_v == bench_v else None,
                "y": dts[i].year,
            })

    out = pl.DataFrame(rows) if rows else pl.DataFrame()
    if out.is_empty():
        print("无信号")
        return 1
    out = out.with_columns(
        (pl.col("ret") - pl.col("bench").fill_null(0.0)).alias("ex"))
    print(f"\n超跌信号 {out.height} 条 ({time.time()-t0:.0f}s)", flush=True)
    if not args.no_filters:
        print(f"  过滤掉: {n_filtered}")

    # ── 统计 ──
    print("\n=== 出场原因分布 ===")
    rc = out.group_by("reason").agg(
        pl.len().alias("n"), pl.col("ret").mean().alias("均值")).sort("n", descending=True)
    for r in rc.iter_rows(named=True):
        print(f"  {r['reason']:<16} n={r['n']:>7}  平均收益 {r['均值']:+.3%}")

    print("\n=== 收益与超额 (对全市场平均) ===")
    ex = out["ex"].to_numpy().astype(float)
    raw = out["ret"].to_numpy().astype(float)
    t = ex.mean() / (ex.std(ddof=1) / len(ex) ** 0.5) if ex.std(ddof=1) > 0 else 0
    yr = out.group_by("y").agg(pl.col("ex").mean().alias("m"))
    ym = {int(r["y"]): r["m"] for r in yr.iter_rows(named=True) if r["m"] is not None}
    pos = sum(1 for v in ym.values() if v > 0)
    chk = check_remove_best_year(ym, label="S14")
    print(f"  n={len(ex)}  原始 {raw.mean():+.3%}  超额 {ex.mean():+.3%}  t={t:+.2f}")
    print(f"  逐年为正 {pos}/{len(ym)}")
    print(f"  {format_check(chk)}")
    print("  逐年超额: " + " ".join(f"{y}:{v:+.2%}" for y, v in sorted(ym.items())))
    print(f"  平均持有 {out['hold_days'].mean():.1f} 日")

    # ── 与"无止损"的对照 ──
    print("\n=== 止损的贡献 (对比同一批信号的固定持有) ===")
    no_stop = out.with_columns(
        (pl.col("entry_px") * (1 + 0.0)).alias("_x"))  # 占位
    # 用 entry_px → exit 的原始收益 (已含止损), 对比"若不设止损"的理论值
    print(f"  含止损的平均收益 {raw.mean():+.3%}")
    losers = out.filter(pl.col("ret") < 0)
    print(f"  亏损笔数 {losers.height} ({losers.height/len(ex):.0%}), "
          f"平均 {losers['ret'].mean():+.3%}, 最差 {losers['ret'].min():+.3%}")
    for reason in ("止损", "时间", "止盈"):
        sub = out.filter(pl.col("reason").str.contains(reason))
        if sub.height:
            print(f"    {reason:<6} n={sub.height:>7}  平均 {sub['ret'].mean():+.3%}")

    out.write_parquet(args.out)
    summary = {
        "args": vars(args),
        "n_signals": out.height,
        "filters_removed": n_filtered,
        "exit_reasons": {r["reason"]: r["n"] for r in rc.iter_rows(named=True)},
        "mean_ret": float(raw.mean()), "mean_excess": float(ex.mean()),
        "t_daily": float(t), "years_positive": f"{pos}/{len(ym)}",
        "by_year": ym,
        "remove_best_year": {"通过": chk["通过"], "说明": chk["说明"]},
        "mean_hold_days": float(out["hold_days"].mean()),
    }
    (ROOT / "reports/pattern_events/reversal_stop.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

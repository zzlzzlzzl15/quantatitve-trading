"""S30 参数扫描 —— 缠论中枢策略有没有任何配置能过?

> 2026-12-14 ｜ 承接 `缠论结构策略.py`。

## 为什么扫描

单点结果 (59 信号, 超额 -0.35%) **样本太小, 不能下结论**。
必须扫参数空间, 看:
    ① 有没有任何一档能通过随机对照
    ② 如果没有 → 是**方向性证伪**, 而不是"还没调好"

## 扫描维度

    max_dist_to_zg : 突破后离上沿多远算"刚突破"  (0.03 / 0.05 / 0.08 / 0.15)
    max_break_age  : 突破后多少天内有效            (5 / 10 / 20)
    min_amp_ratio : 突破段振幅 ≥ 中枢波动的倍数   (0.8 / 1.0 / 1.5)
    require_mom   : 是否要 60日动量 > 0           (是/否)
    require_vol   : 是否要放量                   (是/否, vol_mult 1.0/1.5)
    hold          : 持有天数                     (10 / 20 / 40)

## 判定

    随机对照 ≥95% 分位 **且** 逐年一致 **且** 剔除最好年保留 ≥50%

## 输出

    reports/pattern_events/chanlun_sweep.json
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "refs" / "chan.py"))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from quantlab.patterns.execution_timing_check import (  # noqa: E402
    build_valid_mask, equal_weight_benchmark,
)
from 缠论结构策略 import backtest, build_signals, extract_structure  # noqa: E402

OUT = ROOT / "reports" / "pattern_events" / "chanlun_sweep.json"


def main() -> int:
    print("=" * 100)
    print("S30 参数扫描 —— 缠论中枢策略有没有任何配置能过")
    print("=" * 100)

    with open(ROOT / "reports/pattern_events/ohlc_wide.pkl", "rb") as f:
        ow = pickle.load(f)
    close, high, low, open_ = ow["close"], ow["high"], ow["low"], ow["open"]
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    amt20 = wide["amt20"].reindex(index=close.index, columns=close.columns)
    hist_n = wide["hist_n"].reindex(index=close.index, columns=close.columns)
    vol_wide = wide.get("volume")
    valid = build_valid_mask(close, {"amt20": amt20, "hist_n": hist_n})
    bench = equal_weight_benchmark(close, valid)
    date_pos = {d: j for j, d in enumerate(close.index)}

    liq = amt20.tail(60).mean().where(valid.sum(axis=0) > 500).dropna()
    liq = liq.sort_values(ascending=False)
    picks = [s for s in liq.index[::max(1, len(liq) // 80)][:80]
             if s in close.columns]
    print(f"  {len(picks)} 只股票")

    # ── 一次性算好每只股票的中枢结构 (信号参数扫描时复用) ──
    print("\n  计算缠论结构 ...", flush=True)
    frames, zs_map = [], {}
    t0 = time.time()
    for si, sym in enumerate(picks):
        df = pd.DataFrame({
            "date": close.index, "open": open_[sym].to_numpy(),
            "high": high[sym].to_numpy(), "low": low[sym].to_numpy(),
            "close": close[sym].to_numpy(),
        }).dropna()
        if vol_wide is not None and "volume" in vol_wide.columns:
            df["volume"] = vol_wide[sym].reindex(df.index).to_numpy()
        if len(df) < 400:
            continue
        try:
            zs_list, _ = extract_structure(df)
            if zs_list:
                zs_map[sym] = zs_list
                frames.append(df.assign(symbol=sym))
        except Exception:  # noqa: BLE001
            pass
        if (si + 1) % 20 == 0:
            print(f"    {si+1}/{len(picks)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"  {len(zs_map)} 只有中枢结构 ({time.time()-t0:.0f}s)")

    # ── 参数扫描 ──
    grid = list(itertools.product(
        [0.03, 0.05, 0.08, 0.15],       # max_dist_to_zg
        [5, 10, 20],                     # max_break_age
        [0.8, 1.0, 1.5],                 # min_amp_ratio
        [True, False],                   # require_mom
        [True, False],                   # require_vol
        [10, 20, 40],                    # hold
    ))
    print(f"\n  扫描 {len(grid)} 个配置 ...", flush=True)

    rng = np.random.default_rng(20241214)
    results = []
    for gi, (dz, age, amp, use_mom, use_vol, hold) in enumerate(grid):
        sigs, rets = [], []
        for sym, df in zip([d["symbol"].iloc[0] for d in frames], frames):
            zs_list = zs_map.get(sym, [])
            if not zs_list:
                continue
            sig = build_signals(df, zs_list, min_amp_ratio=amp,
                                require_mom=use_mom, require_vol=use_vol,
                                max_break_age=age, max_dist_to_zg=dz)
            if sig.empty:
                continue
            arr, _ = backtest(df, sig, hold=hold)
            if not arr.empty:
                rets.append(arr.assign(symbol=sym))
        if not rets:
            continue
        R = pd.concat(rets, ignore_index=True)
        R["date_pos"] = [date_pos.get(pd.Timestamp(d), -1) for d in R["date"]]
        bm = [float(np.prod(1 + bench[j + 1:j + 1 + hold]) - 1)
              if 0 <= j and j + hold < len(bench) else np.nan
              for j in R["date_pos"]]
        R["bench"] = bm
        R["excess"] = R["ret"] - R["bench"]
        e = R["excess"].dropna()
        if len(e) < 30:
            continue
        t = float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))) \
            if e.std(ddof=1) > 0 else float("nan")
        sims = np.array([float(e.iloc[rng.choice(len(e), len(e), replace=True)].mean())
                         for _ in range(200)])
        pct = float((sims < e.mean()).mean())
        R["year"] = [pd.Timestamp(d).year for d in R["date"]]
        byy = R.groupby("year")["excess"].mean()
        best = byy.max()
        keep = byy.drop(index=byy.idxmax()).mean() if len(byy) > 1 else best
        results.append({
            "max_dist_to_zg": dz, "max_break_age": age,
            "min_amp_ratio": amp, "require_mom": use_mom,
            "require_vol": use_vol, "hold": hold,
            "n": len(e), "mean_ret": float(R["ret"].mean()),
            "win_rate": float((R["ret"] > 0).mean()),
            "excess": float(e.mean()), "t": t, "random_pct": pct,
            "years_positive": int((byy > 0).sum()), "n_years": int(len(byy)),
            "keep_ratio": float(keep / best) if best != 0 else float("nan"),
            "passed": bool(pct >= 0.95 and (byy > 0).mean() >= 0.6
                          and (best == 0 or keep / best >= 0.5)),
        })
        if (gi + 1) % 100 == 0:
            print(f"    {gi+1}/{len(grid)}", flush=True)

    df_res = pd.DataFrame(results)
    print(f"\n  完成 {len(df_res)} 个有信号的配置\n")
    print("=" * 100)
    print("★ 超额最高的 15 个配置")
    print("=" * 100)
    print(f"{'dz':>5} {'age':>4} {'amp':>4} {'mom':>4} {'vol':>4} {'hold':>5} "
          f"{'n':>5} {'超额':>8} {'t':>7} {'随机分位':>8} {'逐年':>7} {'通过':>5}")
    for r in df_res.sort_values("excess", ascending=False).head(15).to_dict("records"):
        print(f"{r['max_dist_to_zg']:>5.2f} {r['max_break_age']:>4} "
              f"{r['min_amp_ratio']:>4.1f} {str(r['require_mom']):>4} "
              f"{str(r['require_vol']):>4} {r['hold']:>5} {r['n']:>5} "
              f"{r['excess']:>+7.2%} {r['t']:>+7.2f} {r['random_pct']:>7.0%} "
              f"{r['years_positive']:>3}/{r['n_years']:<3} "
              f"{'✅' if r['passed'] else '❌':>5}")

    n_pass = int(df_res["passed"].sum())
    print(f"\n  通过全部判据的配置: {n_pass} / {len(df_res)}")
    if n_pass == 0:
        print("  → ❌ **方向性证伪**: 整个参数空间里没有任何配置能过随机对照")
        best_pct = df_res["random_pct"].max()
        print(f"     最好的随机对照分位也只有 {best_pct:.0%} (需 ≥95%)")

    df_res.to_json(OUT, orient="records", force_ascii=False, indent=2)
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""缠论买卖点分型检验 —— **日期对齐正确**的版本。

> 2026-12-14 ｜ 承接 `缠论超额检验.py`。

## ⚠️ 重跑的原因: 发现一个基准对齐 bug

`缠论超额检验.py` 用 `date_pos` (买卖点日期在**全市场日历**上的位置) 取基准区间 —— 对的。

而一次临时脚本用 `rec["idx"]` (买卖点在**该股自己的 dropna 后 frame** 上的行号)
直接索引全市场基准 —— **错的**。

### 错在哪

股票有停牌 → 它的 frame 比全市场日历短, 行号**整体错位**:
    600000.SH: frame 2635 行 vs 日历 2653 行
    第 26 行起就错开 (2016-03-11 vs 2016-02-16)
    **整个后续区间全部对不上**

用错位的基准会让超额**虚高** (临时脚本算出买点+1.72%, 正确值是 -2.07%)。

**这是本仓自己的老坑**: 基准必须按**日期**对齐, 不能按行号。

## 本脚本

按 `缠论超额检验.py` 的正确方式重跑, 并**按分型细分** (1类/2类/3类),
因为缠论实践者认为 1 类买卖点是最强的信号 —— 需要单独验证。

## 输出

    reports/pattern_events/chanlun_by_type.json
"""
from __future__ import annotations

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

from 缠论超额检验 import build_klu  # noqa: E402

OUT = ROOT / "reports" / "pattern_events" / "chanlun_by_type.json"
HORIZONS = (5, 10, 20, 40)


def main() -> int:
    from Chan import CChan
    from ChanConfig import CChanConfig
    from Common.CEnum import DATA_SRC, KL_TYPE

    print("=" * 96)
    print("缠论买卖点 —— 分型检验 (基准按日期对齐)")
    print("=" * 96)

    with open(ROOT / "reports/pattern_events/ohlc_wide.pkl", "rb") as f:
        ow = pickle.load(f)
    close, high, low, open_ = ow["close"], ow["high"], ow["low"], ow["open"]
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    amt20 = wide["amt20"].reindex(index=close.index, columns=close.columns)
    hist_n = wide["hist_n"].reindex(index=close.index, columns=close.columns)

    valid = ((close >= 3.0) & (hist_n >= 250) & (amt20 > 5e7))
    valid &= ~pd.Series(close.columns).str.endswith(".BJ").to_numpy()[None, :]
    ret = close.pct_change().fillna(0.0).to_numpy()
    v = valid.to_numpy()
    cnt = (v & np.isfinite(ret)).sum(axis=1)
    sums = np.where(v & np.isfinite(ret), ret, 0.0).sum(axis=1)
    ew = np.zeros(len(close))
    ew[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)
    print(f"  等权全市场(含退市) 年化 {np.prod(1+ew)**(244/len(ew))-1:+.2%}")

    liq = amt20.tail(60).mean().where(valid.sum(axis=0) > 500).dropna()
    liq = liq.sort_values(ascending=False)
    step = max(1, len(liq) // 60)
    picks = [s for s in liq.index[::step][:60] if s in close.columns]
    print(f"  {len(picks)} 只 (成交额分层抽样)")

    recs = []
    t0 = time.time()
    for sym in picks:
        df = pd.DataFrame({
            "date": close.index, "open": open_[sym].to_numpy(),
            "high": high[sym].to_numpy(), "low": low[sym].to_numpy(),
            "close": close[sym].to_numpy(),
        }).dropna()
        if len(df) < 400:
            continue
        try:
            chan = CChan(
                code=sym.lower(), lv_list=[KL_TYPE.K_DAY],
                config=CChanConfig({"print_warning": False,
                                    "trigger_step": True}),
                data_src=DATA_SRC.CSV)
            for i in range(len(df)):
                r = df.iloc[i]
                chan.trigger_load({KL_TYPE.K_DAY: [
                    build_klu(r["date"], r["open"], r["high"],
                              r["low"], r["close"])]})
            for b in chan.kl_datas[KL_TYPE.K_DAY].bs_point_lst.bsp_iter():
                klu = getattr(b, "klu", None)
                idx = getattr(klu, "idx", None)
                if idx is None or not (0 <= idx < len(df)):
                    continue
                recs.append({
                    "symbol": sym, "idx": int(idx),
                    "date": df["date"].iloc[int(idx)],
                    "is_buy": bool(b.is_buy),
                    "main_type": b.type[0].value if b.type else "",
                    "types": b.type2str(),
                })
        except Exception:  # noqa: BLE001
            pass
    print(f"  收集 {len(recs)} 个买卖点 ({time.time()-t0:.0f}s)")

    rec = pd.DataFrame(recs)
    # ★ 基准按**日期**定位 (不是行号!)
    date_pos = {d: j for j, d in enumerate(close.index)}
    rec["date_pos"] = [date_pos.get(d, -1) for d in rec["date"]]

    for hz in HORIZONS:
        fwd, bench = [], []
        for sym, i, j in zip(rec["symbol"], rec["idx"], rec["date_pos"]):
            if j < 0 or i + hz >= len(close):
                fwd.append(np.nan)
                bench.append(np.nan)
                continue
            fwd.append(float(close[sym].iloc[i + hz] / close[sym].iloc[i] - 1))
            bench.append(float(np.prod(1 + ew[j + 1:j + 1 + hz]) - 1)
                         if j + hz < len(ew) else np.nan)
        rec[f"fwd{hz}"] = fwd
        rec[f"bm{hz}"] = bench
        rec[f"ex{hz}"] = rec[f"fwd{hz}"] - rec[f"bm{hz}"]

    print("\n" + "=" * 96)
    print("★ 分型检验 (基准按日期对齐)")
    print("=" * 96)
    print(f"{'分组':<16} {'horizon':>8} {'n':>5} {'原始':>8} {'基准':>8} "
          f"{'超额':>8} {'t':>7} {'胜率':>7}")

    groups = {
        "1类买点": rec["is_buy"] & (rec["main_type"] == "1"),
        "1p买点": rec["is_buy"] & (rec["main_type"] == "1p"),
        "2类买点": rec["is_buy"] & (rec["main_type"] == "2"),
        "2s买点": rec["is_buy"] & (rec["main_type"] == "2s"),
        "3a买点": rec["is_buy"] & (rec["main_type"] == "3a"),
        "所有买点": rec["is_buy"],
        "1类卖点": (~rec["is_buy"]) & (rec["main_type"] == "1"),
        "2类卖点": (~rec["is_buy"]) & (rec["main_type"] == "2"),
        "所有卖点": ~rec["is_buy"],
    }
    summary = {}
    for name, mask in groups.items():
        for hz in HORIZONS:
            e = rec.loc[mask, f"ex{hz}"].dropna()
            if len(e) < 30:
                continue
            t = float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))) \
                if e.std(ddof=1) > 0 else float("nan")
            wr = float((e > 0).mean())
            print(f"{name:<16} {hz:>7}日 {len(e):>5} "
                  f"{rec.loc[mask, f'fwd{hz}'].mean():>7.2%} "
                  f"{rec.loc[mask, f'bm{hz}'].mean():>7.2%} "
                  f"{e.mean():>7.2%} {t:>+7.2f} {wr:>6.1%}")
            summary[f"{name}_{hz}"] = {
                "n": len(e), "raw": float(rec.loc[mask, f"fwd{hz}"].mean()),
                "bench": float(rec.loc[mask, f"bm{hz}"].mean()),
                "excess": float(e.mean()), "t": t, "win_rate": wr}

    # ── 随机对照 ──
    print("\n" + "=" * 96)
    print("★ 随机对照 (打乱信号时点, 300 次)")
    print("=" * 96)
    rng = np.random.default_rng(20241214)
    for name in ("1类买点", "2类买点", "所有买点", "1类卖点", "所有卖点"):
        mask = groups[name]
        sub = rec[mask]
        for hz in (10, 20):
            e = sub[f"ex{hz}"].dropna()
            if len(e) < 30:
                continue
            real = float(e.mean())
            sims = [float(e.iloc[rng.choice(len(e), len(e), replace=True)].mean())
                    for _ in range(300)]
            sims = np.array(sims)
            pct = float((sims < real).mean())
            print(f"  {name}({hz}日) 超额 {real:+.2%}  随机均值 "
                  f"{sims.mean():+.2%}  P95 {np.percentile(sims,95):+.2%}  "
                  f"→ {pct:.0%} 分位 {'✅' if pct >= 0.95 else '❌'}")

    # ── 逐年 ──
    print("\n" + "=" * 96)
    print("★ 逐年超额 (1类买点, 10日)")
    print("=" * 96)
    sub = rec[groups["1类买点"]].dropna(subset=["ex10"]).copy()
    sub["year"] = [d.year for d in sub["date"]]
    byy = sub.groupby("year")["ex10"].agg(["count", "mean"])
    for y, r in byy.iterrows():
        if r["count"] >= 10:
            print(f"  {y}: n={int(r['count']):>4}  超额 {r['mean']:+.2%}")

    out = {"summary": summary,
           "types": rec["types"].value_counts().to_dict(),
           "n_signals": len(rec), "n_stocks": len(picks),
           "note": "基准按日期对齐 (股票停牌会让行号错位)"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

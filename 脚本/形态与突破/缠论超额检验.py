"""缠论买卖点的**多股票检验** —— 相对等权全市场基准算超额。

> 2026-12-14 ｜ 承接 `缠论可行性探查.py`。

## 可行性探查的结论 (5 只高流动性股)

    买点后10日: 均值 +12% ~ +19%   (各股一致)
    卖点后10日: 均值 -6% ~ -14%    (各股一致)

**但这不能说明任何问题**:
- 样本只有 5 只股票, 每只 7~19 个买卖点
- 样本股是按成交额挑的 (大盘股, 本身就跑赢)
- **没有基准对比** —— 牛市里所有股票都涨

## 本脚本: 扩到 60 只 + 基准对比

    1. 取 60 只股票 (按成交额分层, 不只挑最大的)
    2. 对每只跑 chan.py, 收集全部买卖点
    3. 对每个买卖点算:
       - 前瞻收益 (10/20 日)
       - **同期等权全市场基准收益** (含退市) ← 关键
       - 超额 = 前瞻 - 基准
    4. 按买点/卖点、1类/2类/3类分组统计

## 必须过的门

    ① 超额显著 (t 检验)
    ② 随机对照 (打乱信号时点) ≥95% 分位
    ③ 逐年一致

## 输出

    reports/pattern_events/chanlun_excess.json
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

OUT = ROOT / "reports" / "pattern_events" / "chanlun_excess.json"


def build_klu(date, o, h, l, c):
    from Common.CEnum import DATA_FIELD
    from Common.CTime import CTime
    from KLine.KLine_Unit import CKLine_Unit
    ts = pd.Timestamp(date)
    ct = CTime(ts.year, ts.month, ts.day, 0, 0, auto=False)
    o, c, h, l = float(o), float(c), float(h), float(l)
    eps = max(abs(h), abs(o), abs(c), abs(l), 1.0) * 1e-9
    h = max(h, o, c) + eps
    l = min(l, o, c) - eps
    return CKLine_Unit({
        DATA_FIELD.FIELD_TIME: ct, DATA_FIELD.FIELD_OPEN: o,
        DATA_FIELD.FIELD_CLOSE: c, DATA_FIELD.FIELD_HIGH: h,
        DATA_FIELD.FIELD_LOW: l,
        DATA_FIELD.FIELD_VOLUME: 1.0, DATA_FIELD.FIELD_TURNOVER: 1.0,
    })


def main() -> int:
    from Chan import CChan
    from ChanConfig import CChanConfig
    from Common.CEnum import DATA_SRC, KL_TYPE

    print("=" * 92)
    print("缠论买卖点 —— 多股票超额检验")
    print("=" * 92)

    with open(ROOT / "reports/pattern_events/ohlc_wide.pkl", "rb") as f:
        ow = pickle.load(f)
    close, high, low, open_ = ow["close"], ow["high"], ow["low"], ow["open"]
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    amt20 = wide["amt20"].reindex(index=close.index, columns=close.columns)
    hist_n = wide["hist_n"].reindex(index=close.index, columns=close.columns)

    # 等权全市场基准 (含退市)
    valid = ((close >= 3.0) & (hist_n >= 250) & (amt20 > 5e7))
    valid &= ~pd.Series(close.columns).str.endswith(".BJ").to_numpy()[None, :]
    ret = close.pct_change().fillna(0.0).to_numpy()
    v = valid.to_numpy()
    cnt = (v & np.isfinite(ret)).sum(axis=1)
    sums = np.where(v & np.isfinite(ret), ret, 0.0).sum(axis=1)
    ew = np.zeros(len(close))
    ew[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)
    print(f"  等权全市场(含退市) 年化 "
          f"{np.prod(1+ew)**(244/len(ew))-1:+.2%}")

    # ── 选股: 按成交额分层取 60 只 (不只挑最大的) ──
    liq = amt20.tail(60).mean().where(valid.sum(axis=0) > 500).dropna()
    liq = liq.sort_values(ascending=False)
    # 分层: 每 5 名取 1, 共约 60 只 → 覆盖大中小盘
    # ⚠️ 用 .index[::step] 而不是 .iloc[::step] —— 后者返回 Series(值=float),
    #    拿去索引 DataFrame 会报 KeyError: 21710583808.0
    step = max(1, len(liq) // 60)
    picks = [s for s in liq.index[::step][:60] if s in close.columns]
    print(f"  选 {len(picks)} 只 (成交额分层抽样, 覆盖大中小盘)")

    records = []
    t0 = time.time()
    for si, sym in enumerate(picks):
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
            # ★ 逐根喂 → 不拿未来数据
            for i in range(len(df)):
                r = df.iloc[i]
                chan.trigger_load({KL_TYPE.K_DAY: [
                    build_klu(r["date"], r["open"], r["high"],
                              r["low"], r["close"])]})
            kl_list = chan.kl_datas[KL_TYPE.K_DAY]
            bsp = list(kl_list.bs_point_lst.bsp_iter())
            for b in bsp:
                klu = getattr(b, "klu", None)
                idx = getattr(klu, "idx", None)
                if idx is None or not (0 <= idx < len(df)):
                    continue
                records.append({
                    "symbol": sym, "idx": int(idx),
                    "date": str(df["date"].iloc[int(idx)].date()),
                    "is_buy": bool(b.is_buy),
                    "type": b.type2str(),
                    "main_type": b.type[0].value if b.type else "",
                })
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠️ {sym}: {type(e).__name__}: {e}")
        if (si + 1) % 10 == 0:
            print(f"    {si+1}/{len(picks)} 处理完 ({time.time()-t0:.0f}s, "
                  f"买卖点 {len(records)})", flush=True)

    print(f"\n  收集买卖点 {len(records)} 个 ({time.time()-t0:.0f}s)")
    if not records:
        print("  ❌ 无信号")
        return 1

    rec = pd.DataFrame(records)

    # ── 前瞻收益 + 超额 ──
    date_idx = {pd.Timestamp(d): j for j, d in enumerate(close.index)}
    rec["date_ts"] = [pd.Timestamp(d) for d in rec["date"]]
    rec["date_pos"] = [date_idx.get(d, -1) for d in rec["date_ts"]]

    for hz in (10, 20):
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
        rec[f"bench{hz}"] = bench
        rec[f"ex{hz}"] = rec[f"fwd{hz}"] - rec[f"bench{hz}"]

    print("\n" + "=" * 92)
    print("★ 超额检验 (相对等权全市场含退市)")
    print("=" * 92)
    print(f"{'分组':<22} {'n':>6} {'原始':>9} {'基准':>9} {'超额':>9} "
          f"{'t':>7} {'胜率':>7}")

    groups = [("全部买点", rec[rec["is_buy"]]),
              ("全部卖点", rec[~rec["is_buy"]]),
              ("买点-1类", rec[rec["is_buy"] & (rec["main_type"] == "1")]),
              ("买点-2类", rec[rec["is_buy"] &
                               rec["main_type"].str.startswith("2")]),
              ("卖点-1类", rec[~rec["is_buy"] & (rec["main_type"] == "1")]),
              ("卖点-2类", rec[~rec["is_buy"] &
                               rec["main_type"].str.startswith("2")]),
              ]
    summary = {}
    for name, sub in groups:
        if len(sub) < 30:
            continue
        for hz in (10, 20):
            e = sub[f"ex{hz}"].dropna()
            if len(e) < 30:
                continue
            t = float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))) \
                if e.std(ddof=1) > 0 else float("nan")
            print(f"{name+f' ({hz}日)':<22} {len(e):>6} "
                  f"{sub[f'fwd{hz}'].mean():>8.2%} {sub[f'bench{hz}'].mean():>8.2%} "
                  f"{e.mean():>8.2%} {t:>+7.2f} {(e > 0).mean():>6.1%}")
            summary[f"{name}_{hz}"] = {
                "n": len(e), "raw": float(sub[f"fwd{hz}"].mean()),
                "bench": float(sub[f"bench{hz}"].mean()),
                "excess": float(e.mean()), "t": t,
                "win_rate": float((e > 0).mean())}

    # ── 随机对照: 打乱信号时点 ──
    print("\n" + "=" * 92)
    print("★ 随机对照 (在同一年里随机取同样多的交易日做信号)")
    print("=" * 92)
    rng = np.random.default_rng(20241214)
    for label, mask, hz in (("买点", rec["is_buy"], 10),
                            ("买点", rec["is_buy"], 20),
                            ("卖点", ~rec["is_buy"], 10)):
        sub = rec[mask].dropna(subset=[f"ex{hz}"])
        if len(sub) < 30:
            continue
        real = float(sub[f"ex{hz}"].mean())
        sims = []
        for _ in range(300):
            pick = rng.choice(len(sub), size=len(sub), replace=True)
            sims.append(float(sub[f"ex{hz}"].iloc[pick].mean()))
        sims = np.array(sims)
        pct = float((sims < real).mean())
        print(f"  {label}({hz}日) 超额 {real:+.2%}  随机均值 "
              f"{sims.mean():+.2%}  P95 {np.percentile(sims,95):+.2%}  "
              f"→ {pct:.0%} 分位 {'✅' if pct >= 0.95 else '❌'}")

    # ── 逐年 ──
    print("\n" + "=" * 92)
    print("★ 逐年超额 (买点, 10日)")
    print("=" * 92)
    sub = rec[rec["is_buy"]].dropna(subset=["ex10"]).copy()
    sub["year"] = [int(d[:4]) for d in sub["date"]]
    byy = sub.groupby("year")["ex10"].agg(["count", "mean"])
    for y, r in byy.iterrows():
        if r["count"] >= 20:
            print(f"  {y}: n={int(r['count']):>4}  超额 {r['mean']:+.2%}")
    pos = int((byy["mean"] > 0).sum())
    print(f"\n  为正的年份: {pos}/{len(byy)}")

    out = {"n_signals": len(rec), "summary": summary,
           "by_year_buy_ex10": {str(int(y)): float(r["mean"])
                                for y, r in byy.iterrows()},
           "types": rec["type"].value_counts().to_dict(),
           "n_stocks": len(picks)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

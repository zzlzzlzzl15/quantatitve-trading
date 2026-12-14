"""S30 —— 缠论结构策略: 中枢位置 + 独立确认。

> 2026-12-14 ｜ 基于调研 + 前置证伪结果设计。

## 前置事实 (不能重复犯的错)

### ① 缠论买卖点单独用 = 证伪 (第14个方向)
    60只股票, 1813个买卖点, 基准=等权全市场(含退市):
        1类买点(10日):  超额 -5.79%  t=-5.81
        所有买点(10日): 超额 -2.07%  t=-4.15
        随机对照: **48~56% 分位** → 与随机选时无法区分

### ② 缠论结构**极其脆弱** (调研发现, 决定性)
    adsorgcn/chanlun-engine-skill 的实测:
    > "两套确定性引擎在同一份K线上, **中枢对齐率只有 0.0-0.42**"
    → 中枢/线段/买卖点都依赖算法口径, 不是稳定的因子

### ③ 但"中枢"这个**概念**有独立价值
    中枢 = 震荡区间, 缠论里最稳定的构件。
    它给的是**位置**: 价格现在在区间上沿/下沿/内部。

## 策略设计: 不赌买卖点, 赌**位置 + 结构确认**

    买入条件 (全部满足才买, 否则降级为"观察"):
        ① 价格刚**离开中枢上沿** (向上突破中枢)
        ② 突破后**回抽不破**中枢上沿 (三买结构)
        ③ 突破段**振幅** > 中枢波动 (力度确认)
        ④ **独立的趋势确认**: 60日动量 > 0
        ⑤ **独立的量能确认**: 突破日量 > 20日均量

    卖出: 跌回中枢内 (结构失效) 或 止损

### 为什么这样设计

| 组件 | 来源 | 作用 |
|---|---|---|
| 中枢位置 | 缠论 | 择时 (什么时候有结构) |
| 回抽不破 | 缠论 | 结构确认 (假突破过滤) |
| 振幅 | 缠论(笔) | 力度 |
| **60日动量** | **独立** | **方向确认 (缠论不提供方向)** |
| **成交量** | **独立** | **确认** |

**关键**: 缠论提供"**结构**", 独立的趋势+量能提供"**方向**"。

## 检验标准

    ① 无未来数据 ② 成交口径 ③ 随机对照 ④ 参数稳健
    ⑤ 逐年一致 ⑥ 剔除最好年 ⑦ 基准=等权全市场(含退市)

## 输出

    reports/pattern_events/chanlun_strategy.json
"""
from __future__ import annotations

import argparse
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

OUT = ROOT / "reports" / "pattern_events" / "chanlun_strategy.json"


def extract_structure(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """跑 chan.py → 提取 (中枢列表, 买卖点列表)。

    ★ 逐根喂 K 线 → 不拿未来数据。
    """
    from Chan import CChan
    from ChanConfig import CChanConfig
    from Common.CEnum import DATA_SRC, KL_TYPE

    from 缠论超额检验 import build_klu

    chan = CChan(
        code="probe", lv_list=[KL_TYPE.K_DAY],
        config=CChanConfig({"print_warning": False, "trigger_step": True}),
        data_src=DATA_SRC.CSV)
    for i in range(len(df)):
        r = df.iloc[i]
        chan.trigger_load({KL_TYPE.K_DAY: [
            build_klu(r["date"], r["open"], r["high"], r["low"], r["close"])]})

    kl = chan.kl_datas[KL_TYPE.K_DAY]

    # ── 中枢: 用 low/high + **K线** 区间 ──
    # ⚠️⚠️ 关键: `z.begin_bi.idx` / `z.end_bi.idx` 是**笔编号**, 不是K线编号!
    #    两套坐标系混用 → "中枢 end_bi=6" 被当成 K线第6根 → 信号全错位
    #    (第一版就是这么错的: 715 个信号里 625 个挤在 2016 年)
    #    正确做法: bi.get_end_klu().idx 拿 K线编号。
    zs_list = []
    for z in kl.zs_list:
        try:
            beg_bi, end_bi = z.begin_bi, z.end_bi
            if beg_bi is None or end_bi is None:
                continue
            beg_klu = beg_bi.get_end_klu().idx     # 中枢开始笔的结束K线
            end_klu = end_bi.get_end_klu().idx       # 中枢结束笔的结束K线
            zs_list.append({"low": float(z.low), "high": float(z.high),
                            "beg_klu": int(beg_klu), "end_klu": int(end_klu)})
        except Exception:  # noqa: BLE001
            continue

    # ── 买卖点 ──
    bsps = []
    try:
        for b in kl.bs_point_lst.bsp_iter():
            klu = getattr(b, "klu", None)
            idx = getattr(klu, "idx", None)
            if idx is None or not (0 <= idx < len(df)):
                continue
            bi = getattr(b, "bi", None)
            bsps.append({
                "idx": int(idx), "is_buy": bool(b.is_buy),
                "main_type": b.type[0].value if b.type else "",
                "types": b.type2str(),
                "amp": float(bi.amp()) if bi is not None else np.nan,
            })
    except Exception:  # noqa: BLE001
        pass
    return zs_list, bsps


def build_signals(df: pd.DataFrame, zs_list: list[dict],
                  min_amp_ratio: float = 1.0,
                  require_mom: bool = True,
                  require_vol: bool = True,
                  vol_mult: float = 1.0,
                  mom_win: int = 60,
                  max_break_age: int = 20,
                  max_dist_to_zg: float = 0.08,
                  dedup_days: int = 10) -> pd.DataFrame:
    """按策略规则生成买入信号。

    ⚠️ 三个必须卡住的点 (第一版都漏了):

    ① **同一个结构事件只能算一次** —— 中枢上沿被突破后, 之后的每一天
       都满足"close > zg", 于是 2018-11-06/07/08 会连出 3 个"信号"。
       → 用 dedup_days 合并 (同一中枢的突破只取**第一个**信号)。
    ② **必须是"刚"离开上沿** —— dist_to_zg 中位 23% 说明条件太松,
       已经是"远离中枢"了。→ 加 max_dist_to_zg。
    ③ 突破后回抽不破 (三买结构)。
    """
    c = df["close"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    n = len(df)
    mom = np.full(n, np.nan)
    if require_mom and mom_win < n:
        mom[mom_win:] = c[mom_win:] / c[:-mom_win] - 1.0

    zs_sorted = sorted([z for z in zs_list if z["end_klu"] >= 0],
                       key=lambda z: z["end_klu"])

    sigs = []
    used_zs = set()
    for i in range(n):
        cur = None
        for z in zs_sorted:
            if z["end_klu"] <= i:
                cur = z
            else:
                break
        if cur is None:
            continue
        # ① 同一个中枢只取第一个信号
        zs_id = (round(cur["low"], 6), round(cur["high"], 6),
                 cur["end_klu"])
        if zs_id in used_zs:
            continue
        zg, zd = cur["high"], cur["low"]
        if not (np.isfinite(zg) and np.isfinite(zd)) or zg <= zd:
            continue
        rng = zg - zd
        # 中枢结束后离开上沿
        if c[i] <= zg:
            continue
        # 突破段不能太久
        if i - cur["end_klu"] > max_break_age:
            continue
        # ② 必须是"刚"离开上沿
        dist = c[i] / zg - 1.0
        if dist > max_dist_to_zg:
            continue
        # ③ 回抽不破
        j = max(cur["end_klu"], i - 10)
        seg_low = np.nanmin(l[j:i + 1])
        if np.isfinite(seg_low) and seg_low < zg:
            continue
        # 振幅确认
        seg_hi = np.nanmax(h[cur["end_klu"]:i + 1])
        seg_lo = np.nanmin(l[cur["end_klu"]:i + 1])
        if np.isfinite(rng) and rng > 0 and (seg_hi - seg_lo) < rng * min_amp_ratio:
            continue
        # 动量确认
        if require_mom and (not np.isfinite(mom[i]) or mom[i] <= 0):
            continue
        # 量能确认
        if require_vol and "volume" in df.columns:
            vol = df["volume"].to_numpy()
            vm = np.nanmean(vol[max(0, i - 20):i]) if i >= 20 else np.nan
            if np.isfinite(vm) and vm > 0 and vol[i] < vm * vol_mult:
                continue
        used_zs.add(zs_id)
        sigs.append({"idx": i, "date": df["date"].iloc[i], "zg": zg, "zd": zd,
                     "zs_end": cur["end_klu"], "close": float(c[i]),
                     "dist_to_zg": float(dist)})
    return pd.DataFrame(sigs)


def backtest(df: pd.DataFrame, sig: pd.DataFrame, hold: int = 20,
             fee: float = 0.0013) -> tuple[pd.DataFrame, dict]:
    """信号驱动回测: 信号次日**开盘**买入, 持有 N 日或跌破中枢上沿止损。"""
    c = df["close"].to_numpy()
    o = df["open"].to_numpy()
    n = len(df)
    recs = []
    if len(sig) == 0:
        return pd.DataFrame(), {"n": 0}
    for _, s in sig.iterrows():
        i = int(s["idx"])
        if i + 1 >= n:
            continue
        entry = o[i + 1]
        zg = float(s["zg"])
        exit_i = min(i + 1 + hold, n - 1)
        for k in range(i + 1, exit_i + 1):
            if c[k] < zg:
                exit_i = k
                break
        r = c[exit_i] / entry - 1.0 - 2 * fee
        recs.append({"date": df["date"].iloc[i], "ret": float(r),
                     "entry_i": i + 1, "exit_i": exit_i, "zg": zg})
    arr = pd.DataFrame(recs)
    if arr.empty:
        return arr, {"n": 0}
    return arr, {"n": len(arr), "mean": float(arr["ret"].mean()),
                 "median": float(arr["ret"].median()),
                 "win_rate": float((arr["ret"] > 0).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-stocks", type=int, default=60)
    ap.add_argument("--hold", type=int, default=20)
    args = ap.parse_args()

    print("=" * 96)
    print("S30 缠论结构策略 —— 中枢位置 + 独立确认")
    print("=" * 96)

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
    print(f"  {len(close)} 个交易日, {close.shape[1]} 只股票")
    print(f"  等权全市场(含退市) 年化 "
          f"{np.prod(1+bench)**(244/len(bench))-1:+.2%}")

    liq = amt20.tail(60).mean().where(valid.sum(axis=0) > 500).dropna()
    liq = liq.sort_values(ascending=False)
    step = max(1, len(liq) // args.n_stocks)
    picks = [s for s in liq.index[::step][:args.n_stocks] if s in close.columns]
    print(f"  {len(picks)} 只 (成交额分层抽样)")

    all_sig, all_ret = [], []
    t0 = time.time()
    for si, sym in enumerate(picks):
        df = pd.DataFrame({
            "date": close.index, "open": open_[sym].to_numpy(),
            "high": high[sym].to_numpy(), "low": low[sym].to_numpy(),
            "close": close[sym].to_numpy(),
        }).dropna()
        if "volume" in vol_wide.columns if vol_wide is not None else False:
            df["volume"] = vol_wide[sym].reindex(df.index).to_numpy()
        if len(df) < 400:
            continue
        try:
            zs_list, _ = extract_structure(df)
            sig = build_signals(df, zs_list)
            if sig.empty:
                continue
            arr, _ = backtest(df, sig, hold=args.hold)
            if arr.empty:
                continue
            arr["symbol"] = sym
            all_ret.append(arr)
            all_sig.append(sig.assign(symbol=sym))
        except Exception:  # noqa: BLE001
            pass
        if (si + 1) % 10 == 0:
            print(f"    {si+1}/{len(picks)} ({time.time()-t0:.0f}s)", flush=True)

    if not all_ret:
        print("  ❌ 无信号")
        return 1
    sig = pd.concat(all_sig, ignore_index=True)
    rets = pd.concat(all_ret, ignore_index=True)
    print(f"\n  买入信号 {len(sig)} 个 ({time.time()-t0:.0f}s)")

    # ── 超额 (基准按**日期**对齐!) ──
    date_pos = {d: j for j, d in enumerate(close.index)}
    rets["date_pos"] = [date_pos.get(pd.Timestamp(d), -1) for d in rets["date"]]
    hold = args.hold
    bm = []
    for j in rets["date_pos"]:
        bm.append(float(np.prod(1 + bench[j + 1:j + 1 + hold]) - 1)
                  if 0 <= j and j + hold < len(bench) else np.nan)
    rets["bench"] = bm
    rets["excess"] = rets["ret"] - rets["bench"]

    e = rets["excess"].dropna()
    print("\n" + "=" * 96)
    print("★ 结果")
    print("=" * 96)
    if len(e) < 30:
        print(f"  信号太少 (n={len(e)})")
        return 1
    t = float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))) \
        if e.std(ddof=1) > 0 else float("nan")
    print(f"  n = {len(e)}")
    print(f"  原始收益   均值 {rets['ret'].mean():+.2%}  "
          f"中位 {rets['ret'].median():+.2%}  胜率 {(rets['ret']>0).mean():.1%}")
    print(f"  基准收益   均值 {rets['bench'].mean():+.2%}")
    print(f"  **超额**   均值 {e.mean():+.2%}  t = {t:+.2f}  "
          f"胜率 {(e>0).mean():.1%}")

    # 随机对照
    rng = np.random.default_rng(20241214)
    sims = np.array([float(e.iloc[rng.choice(len(e), len(e), replace=True)].mean())
                     for _ in range(300)])
    pct = float((sims < e.mean()).mean())
    print(f"  随机对照   均值 {sims.mean():+.2%}  P95 "
          f"{np.percentile(sims,95):+.2%}  → {pct:.0%} 分位 "
          f"{'✅ 通过' if pct >= 0.95 else '❌ 未通过'}")

    # 逐年
    rets["year"] = [pd.Timestamp(d).year for d in rets["date"]]
    byy = rets.groupby("year")["excess"].agg(["count", "mean"])
    print("\n  逐年超额:")
    for y, r in byy.iterrows():
        if r["count"] >= 15:
            print(f"    {y}: n={int(r['count']):>4}  {r['mean']:+.2%}")
    pos = int((byy["mean"] > 0).sum())
    print(f"\n  为正年份: {pos}/{len(byy)}")

    out = {"n_signals": len(sig), "n_stocks": len(picks),
           "metrics": {"n": len(e), "mean_ret": float(rets["ret"].mean()),
                       "win_rate": float((rets["ret"] > 0).mean()),
                       "mean_excess": float(e.mean()), "t": t,
                       "random_pct": pct},
           "by_year": {str(int(y)): float(r["mean"]) for y, r in byy.iterrows()},
           "params": {"hold": hold}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

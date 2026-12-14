"""缠论 (chan.py) 在本仓 A 股数据上的可行性探查。

> 2026-12-14 ｜ 用户需求: "帮我看看网上有没有关于缠论的相关的策略"

## 先问三个问题 (不是"能不能跑", 而是"值不值得做")

1. **能不能跑** —— 框架能否吃我们的复权 OHLC 数据?
2. **信号有没有区分度** —— 买卖点是否真的落在转折处, 而不是随机?
3. **能不能过本仓的检验** —— 随机对照 / 成交口径 / 剔除最好年

**这一步只回答前两个** —— 第三个要等有信号后再算超额。

## 缠论的核心结构 (本仓关心的部分)

    分型 → 笔 → 线段 → 中枢 (ZS) → 背驰 → 买卖点

缠论的买卖点分类 (`BSP_TYPE`):
    1类  — 趋势背驰点 (最强, 趋势末端)
    2类  — 次低点/高点 (1类之后的回抽)
    3类  — 中枢震荡的突破点 (3a=中枢后, 3b=中枢前)

**这是"动态"的** —— 与 S15/S29 的静态截面打分完全不同:
信号随结构演化而出现/消失, 且天然带"位置"概念 (中枢边界)。

## ⚠️ 未来数据的关键机制

`quick_guide.md` 的"如何防止未来信息"说:
> 用 `CChan.trigger_load` 触发计算, 每次触发后框架只拿到**当前位置**的 K 线数据。

所以**必须逐根喂 K 线** (每根喂完就算一次), 不能一次性把全历史灌进去 ——
后者会让笔/线段/中枢用未来数据回填, 信号位置失真。

## 用法

    .venv/bin/python 脚本/形态与突破/缠论可行性探查.py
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

OUT = ROOT / "reports" / "pattern_events" / "chanlun_feasibility.json"


def build_klu(date, o, h, l, c):
    """构造 CKLine_Unit (日线级别)。"""
    from Common.CEnum import DATA_FIELD
    from Common.CTime import CTime
    from KLine.KLine_Unit import CKLine_Unit
    # ⚠️ time 必须是 CTime 对象, 不是字符串 (否则 trigger_load 的
    #    "kline_unit.time > self.klu_last_t" 比较会 TypeError)
    ts = pd.Timestamp(date)
    ct = CTime(ts.year, ts.month, ts.day, 0, 0, auto=False)
    # ⚠️ 复权价有浮点误差: high 可能比 open 小 1e-15 → chan.py 严格校验会抛
    #    "high price is not max of [...]"。加一个相对 epsilon 修正。
    o, c, h, l = float(o), float(c), float(h), float(l)
    eps = max(abs(h), abs(o), abs(c), abs(l), 1.0) * 1e-9
    h = max(h, o, c) + eps
    l = min(l, o, c) - eps
    return CKLine_Unit({
        DATA_FIELD.FIELD_TIME: ct,
        DATA_FIELD.FIELD_OPEN: o,
        DATA_FIELD.FIELD_CLOSE: c,
        DATA_FIELD.FIELD_HIGH: h,
        DATA_FIELD.FIELD_LOW: l,
        DATA_FIELD.FIELD_VOLUME: 1.0,
        DATA_FIELD.FIELD_TURNOVER: 1.0,
    })


def main() -> int:
    from Chan import CChan
    from ChanConfig import CChanConfig
    from Common.CEnum import DATA_SRC, KL_TYPE

    print("=" * 92)
    print("缠论 (chan.py) 可行性探查")
    print("=" * 92)

    print("\n加载 A 股复权 OHLC ...", flush=True)
    with open(ROOT / "reports/pattern_events/ohlc_wide.pkl", "rb") as f:
        ow = pickle.load(f)
    close, high, low, open_ = ow["close"], ow["high"], ow["low"], ow["open"]

    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    amt20 = wide["amt20"].reindex(index=close.index, columns=close.columns)
    valid = close.notna().sum(axis=0) > 500
    liq = amt20.tail(60).mean().where(valid).dropna().sort_values(ascending=False)
    picks = list(liq.index[:5])
    print(f"  {close.shape[0]} 个交易日, {close.shape[1]} 只股票")
    print(f"  样本 (近60日均额最高5只): {picks}")

    results = {}
    for sym in picks:
        df = pd.DataFrame({
            "date": close.index, "open": open_[sym].to_numpy(),
            "high": high[sym].to_numpy(), "low": low[sym].to_numpy(),
            "close": close[sym].to_numpy(),
        }).dropna()
        if len(df) < 300:
            print(f"\n  {sym}: 数据不足 ({len(df)})")
            continue

        t0 = time.time()
        print(f"\n  --- {sym} ({len(df)} 根日K) ---", flush=True)
        try:
            # ⚠️ trigger_step=True → 构造时**不**加载数据 (我们自己喂)
            chan = CChan(
                code=sym.lower(),
                lv_list=[KL_TYPE.K_DAY],
                config=CChanConfig({"print_warning": False,
                                    "trigger_step": True}),
                data_src=DATA_SRC.CSV,
            )
            # ★ 逐根喂, 保证不拿未来数据
            for i in range(len(df)):
                row = df.iloc[i]
                chan.trigger_load({KL_TYPE.K_DAY: [
                    build_klu(row["date"], row["open"], row["high"],
                              row["low"], row["close"])]})

            # 元素挂在**每个级别**的 CKLine_List 上
            kl_list = chan.kl_datas[KL_TYPE.K_DAY]
            bi = kl_list.bi_list
            zs = kl_list.zs_list
            bsp = list(kl_list.bs_point_lst.bsp_iter()) \
                if hasattr(kl_list, "bs_point_lst") else []
            n_bi = len(bi) if bi is not None else 0
            n_zs = len(zs) if zs is not None else 0
            n_bsp = len(bsp)
            print(f"    笔 {n_bi}  中枢 {n_zs}  买卖点 {n_bsp}  "
                  f"({time.time()-t0:.1f}s)")

            detail = {}
            if n_bsp:
                # CBS_Point 有 .type (List[BSP_TYPE]) 和 .is_buy
                types = {}
                for b in bsp:
                    ts = b.type2str() if hasattr(b, "type2str") else str(b.type)
                    key = f"{'买' if b.is_buy else '卖'}:{ts}"
                    types[key] = types.get(key, 0) + 1
                print(f"    买卖点类型: {types}")
                detail["types"] = types

                # 买卖点的前瞻收益 (区分度检验)
                # ★ 用 b.klu.idx (K线在列表中的序号) 定位, 比时间字符串可靠
                fwd10 = df["close"].shift(-10) / df["close"] - 1
                fwd20 = df["close"].shift(-20) / df["close"] - 1
                buy_recs, sell_recs = [], []
                for b in bsp:
                    klu = getattr(b, "klu", None)
                    idx = getattr(klu, "idx", None)
                    if idx is None or not (0 <= idx < len(df)):
                        continue
                    (buy_recs if b.is_buy else sell_recs).append((int(idx), b))

                for label, recs in (("买点", buy_recs), ("卖点", sell_recs)):
                    if not recs:
                        continue
                    for horizon, fwd in (("10日", fwd10), ("20日", fwd20)):
                        vals = [float(fwd.iloc[i]) for i, _ in recs
                                if pd.notna(fwd.iloc[i])]
                        if vals:
                            print(f"    {label}后{horizon}收益: 均值 "
                                  f"{np.mean(vals):+.2%}  中位 "
                                  f"{np.median(vals):+.2%}  n={len(vals)}")
                            detail[f"{label}_fwd{horizon}"] = {
                                "mean": float(np.mean(vals)),
                                "median": float(np.median(vals)),
                                "n": len(vals)}
                detail["n_buy_bsp"] = len(buy_recs)
                detail["n_sell_bsp"] = len(sell_recs)
            results[sym] = {"n_bars": len(df), "n_bi": n_bi, "n_zs": n_zs,
                            "n_bsp": n_bsp, **detail}
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"    ❌ 失败: {type(e).__name__}: {e}")
            traceback.print_exc(limit=4)
            results[sym] = {"error": f"{type(e).__name__}: {e}"}

    print("\n" + "=" * 92)
    print("结果")
    print("=" * 92)
    for k, v in results.items():
        print(f"  {k}: {v}")

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

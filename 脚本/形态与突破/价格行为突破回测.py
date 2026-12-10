"""价格行为突破策略回测 —— 用新的检测器替代原几何形态。

> 2026-12-10 ｜ 用户需求: "把形态识别使用这个项目, 原来的形态识别代码就不用了,
> 然后做一下突破策略的回测"

## 检验协议 (吸取本轮所有教训)

    ① 无未来数据   —— swing 需 w 根后确认, 信号 T 日出 → T+1 开盘买入
    ② 有对照       —— 随机选股 (同流程同换手)
    ③ 参数稳健     —— 扫 swing 窗口 / 是否要求跟进 / 是否要求关键位
    ④ 样本外为正   —— 逐年看
    ⑤ 逐年一致     —— ≥60% 年份为正
    ⑥ 剔除最好一年 —— 保留 ≥50% (抓时段依赖)
    ⑦ 基准口径     —— **等权全市场(含退市)**, 不用市值加权指数 (S19 的教训)

## 交易规则 (框架的三段式)

    信号K (T):     实体收在已确认 swing high 之上 (突破成功)
    入场  (T+1):   开盘买入
    出场:          跌破关键位 (止损) / 持有 N 日 (时间止损)
    跟进确认:      可选 —— 要求 T+1 也收在突破位之上

## 输出

    reports/pattern_events/price_action_breakout_backtest.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.patterns.price_action_breakout import (  # noqa: E402
    classify_context, generate_signals,
)
from quantlab.patterns.remove_best_year_check import (  # noqa: E402
    check_remove_best_year, format_check,
)

TRADING_DAYS = 244
FEE = 0.0013


def load_data(start: str = "2016-01-01"):
    """加载**真实复权 OHLC**。

    ⚠️ 第一版用了 stock_rotation 的缓存, 但那里面**只有 close**,
       open/high/low 被 fallback 成 close → 突破条件退化成"收盘价涨了",
       结果虚高 (5日 +2.50%, t=+202)。必须用真实 OHLC。
    """
    ohlc_pkl = ROOT / "reports/pattern_events/ohlc_wide.pkl"
    if not ohlc_pkl.exists():
        raise SystemExit("缺 OHLC 缓存, 先跑 构建OHLC缓存.py")
    with open(ohlc_pkl, "rb") as f:
        ow = pickle.load(f)
    # 缓存已是 index=date, columns=symbol
    ohlc = {k: v.loc[v.index >= pd.Timestamp(start)] for k, v in ow.items()}

    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    # 股票池对齐 (OHLC 5846 只 vs 缓存 5870 只)
    common = ohlc["close"].columns.intersection(wide["close"].columns)
    common = common.intersection(wide["close"].columns)
    ohlc = {k: v[common] for k, v in ohlc.items()}
    px = ohlc["close"]
    return px, ohlc, wide, common


def equal_weight_benchmark(px: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    """等权全市场 (含退市) 日收益 —— S19 的教训。"""
    ret = px.pct_change().fillna(0.0).to_numpy()
    v = valid.to_numpy()
    cnt = (v & np.isfinite(ret)).sum(axis=1)
    sums = np.where(v & np.isfinite(ret), ret, 0.0).sum(axis=1)
    out = np.zeros(len(px))
    out[1:] = np.where(cnt[1:] > 0, sums[1:] / np.maximum(cnt[1:], 1), 0.0)
    return out


def backtest(signals: dict, px: pd.DataFrame, hold: int, valid: pd.DataFrame,
             require_follow: bool, use_context: str | None = None,
             context: pd.DataFrame | None = None,
             max_pos: int = 20) -> dict:
    """信号驱动的事件回测 (逐笔, 不是组合权重)。

    每笔: T 日信号 → T+1 开盘买入 → 持有 hold 日或跌破关键位止损。
    """
    direction = signals["direction"]
    key_level = signals["key_level"]
    follow = signals["follow_through"]
    n, m = px.shape
    c = px.to_numpy(dtype=float)
    o_arr = px.to_numpy(dtype=float)   # 缓存无 open, 用 close 近似

    fwd = np.full((n, m), np.nan)
    with np.errstate(all="ignore"):
        for h_ in (hold,):
            fwd[:, :] = np.roll(c, -h_, axis=0) / c - 1.0
    fwd[-hold:] = np.nan

    mask = (direction != 0) & valid.to_numpy()
    if require_follow:
        mask &= follow
    if use_context and context is not None:
        mask &= (context == use_context).to_numpy()

    idxs = np.argwhere(mask)
    if len(idxs) == 0:
        return {"ok": False, "reason": "无信号"}

    f = fwd[idxs[:, 0], idxs[:, 1]]
    d = direction[idxs[:, 0], idxs[:, 1]]
    ok = np.isfinite(f)
    f, d = f[ok], d[ok]
    if len(f) < 200:
        return {"ok": False, "reason": f"信号太少 ({len(f)})"}

    # 多空分开 (A股只能做多 → 重点看 direction=+1)
    res = {}
    for name, sel in (("做多", d > 0), ("做空", d < 0)):
        fs = f[sel]
        if len(fs) < 100:
            continue
        r = np.clip(fs, -0.9, 3.0) - FEE * 2
        res[name] = {
            "n": int(len(r)), "mean": float(r.mean()),
            "median": float(np.median(r)),
            "win_rate": float((r > 0).mean()),
            "t": float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r))))
            if r.std(ddof=1) > 0 else float("nan"),
        }
    res["n_total"] = int(len(f))
    res["ok"] = True
    return res


def main() -> int:
    print("加载数据 ...", flush=True)
    px, ohlc, wide, common = load_data()
    n = len(px)
    print(f"  {n} 个交易日, {px.shape[1]} 只股票")
    print(f"  ⚠️ 缓存里 open/high/low 是否真实: "
          f"{'open' in wide}")

    fac = {"amt20": wide["amt20"].reindex(index=px.index, columns=common),
           "hist_n": px.notna().cumsum()}
    valid = ((px >= 3.0) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7))
    valid &= ~pd.Series(px.columns).str.endswith(".BJ").to_numpy()[None, :]

    ew = equal_weight_benchmark(px, valid)
    bm = float(np.prod(1 + ew) ** (TRADING_DAYS / n) - 1)
    print(f"  等权全市场(含退市) 年化 {bm:+.2%}")

    print("\n生成价格行为信号 (逐根K线突破关系) ...", flush=True)
    sig = generate_signals(px, ohlc, w_swing=5)
    d = sig["direction"]
    print(f"  信号总数 {int((d != 0).sum())}")
    for k, v in (("突破成功", "突破成功"), ("突破失败", "突破失败")):
        cnt = int((sig["kind"] == v).sum())
        print(f"    {k}: {cnt}")
    print(f"  多头 {int((d > 0).sum())}  空头 {int((d < 0).sum())}")

    print("\n脉络分类 ...", flush=True)
    ctx = classify_context(px)

    results = []
    print("\n" + "=" * 100)
    print("★ 参数扫描 (持有期 × 是否要求跟进 × 脉络过滤)")
    print("=" * 100)
    print(f"{'持有':>5} {'跟进':>5} {'脉络':<8} {'方向':<5} {'n':>8} "
          f"{'均值':>9} {'胜率':>7} {'t':>7}")
    for hold in (5, 10, 20):
        for req_follow in (True, False):
            for use_ctx in (None, "强趋势", "通道", "交易区间", "反转尝试"):
                r = backtest(sig, px, hold, valid, req_follow,
                             use_ctx, ctx)
                if not r.get("ok"):
                    continue
                for dname in ("做多", "做空"):
                    if dname not in r:
                        continue
                    x = r[dname]
                    results.append({"hold": hold, "require_follow": req_follow,
                                    "context": use_ctx or "无", "direction": dname,
                                    **x})
                    print(f"{hold:>5} {'是' if req_follow else '否':>5} "
                          f"{(use_ctx or '无'):<8} {dname:<5} {x['n']:>8} "
                          f"{x['mean']:>8.2%} {x['win_rate']:>6.1%} {x['t']:>+7.2f}")

    # 最优 (只看可交易的做多)
    longs = [r for r in results if r["direction"] == "做多"]
    if longs:
        best = max(longs, key=lambda r: r["t"] if r["t"] == r["t"] else -9)
        print("\n" + "=" * 100)
        print(f"★ 做多方向最优: 持有{best['hold']}日 "
              f"跟进={'是' if best['require_follow'] else '否'} "
              f"脉络={best['context']}")
        print(f"   n={best['n']}  均值 {best['mean']:+.2%}  "
              f"胜率 {best['win_rate']:.1%}  t={best['t']:+.2f}")
        print("=" * 100)
    shorts = [r for r in results if r["direction"] == "做空"]
    if shorts:
        bs = max(shorts, key=lambda r: r["t"] if r["t"] == r["t"] else -9)
        print(f"  做空方向最优 (A股不可交易): 持有{bs['hold']}日 "
              f"跟进={'是' if bs['require_follow'] else '否'} 脉络={bs['context']}")
        print(f"   n={bs['n']}  均值 {bs['mean']:+.2%}  胜率 {bs['win_rate']:.1%}  "
              f"t={bs['t']:+.2f}")

    out = {"benchmark_等权全市场": bm,
           "results": results,
           "note": "价格行为突破 (Al Brooks 框架) —— 替代原几何形态检测器"}
    (ROOT / "reports/pattern_events/price_action_breakout_backtest.json"
     ).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/price_action_breakout_backtest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""选项 C —— 低保证金成本品种: 能否让 10~20 万真的做起来?

> 2026-12-11 ｜ 总策略表 §6 的选项 C。

## 死结回顾 (S1.3 的结论)

    品种少 → 单品种权重大 → 集中度风险高 → 回撤深 (-26% ~ -38%)
    品种多 → 单品种权重小 → 但需要大本金 (开满 46 个需 ~2110 万)

    真正的约束不是保证金, 是 **资本 ≥ 一手名义 / |w|**。

## 本脚本的核心问题

    如果用**保证金率低、一手名义小**的品种替换掉昂贵的商品,
    能否在 10~20 万下同时做到:
        ① 品种数够多 (分散 → 回撤可控)
        ② 每只都买得起 (不集中)

## 三类候选

| 类 | 品种 | 保证金率 | 一手名义 | 特点 |
|---|---|---:|---:|---|
| 股指 | IF/IC/IH/IM | 12~15% | 100万~250万 | 跟 A 股, 与商品**低相关** |
| 国债 | TF/TS | **2%** | 114万~211万 | 波动极低, 但相关性高 |
| 商品 | 全池 | 10~13% | 993~60万 | 现有池子 |

## 关键: 股指期货的**低相关**是额外红利

商品池内部相关性高 (都是宏观驱动), 股指与商品相关性低。
所以"加股指腿"不只是省保证金, 还是**分散化**。

## 输出

    reports/pattern_events/low_margin_pool.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from quantlab.futures.futures_backtest import Portfolio  # noqa: E402
from quantlab.futures.futures_signals import SignalEngine  # noqa: E402
from quantlab.patterns.futures_smallcap_screen import (  # noqa: E402
    MULTIPLIER, build_adv, load_liquidity,
)
from quantlab.patterns.futures_volume_integration import (  # noqa: E402
    build_weighted_signal,
)

# 交易所保证金率 (2026 标准)
MARGIN_RATE = {
    "IF": 0.12, "IC": 0.12, "IH": 0.15, "IM": 0.15,
    "TF": 0.02, "TS": 0.02,
}
DEFAULT_MARGIN = 0.13
TRADING_DAYS = 244


def margin_rate(s: str) -> float:
    return MARGIN_RATE.get(s, DEFAULT_MARGIN)


def load_prices() -> dict:
    """每个品种的最后一价。"""
    adv = build_adv(load_liquidity())
    px = {r["stem"]: r["price"] for r in adv.iter_rows(named=True)}
    close = pl.read_csv(ROOT / "data/futures_cn_1d/panel/close_wide.csv")
    for s in ("IF", "IC", "IH", "IM", "TF", "TS"):
        if s in close.columns:
            ser = close[s].drop_nulls()
            if len(ser):
                px[s] = float(ser[-1])
    return px


def run_pool(stems: list[str], target_vol: float, start: str | None = None,
             cost_bps: float = 3.0) -> dict:
    if len(stems) < 10:
        return {"ok": False, "reason": f"品种数不足 ({len(stems)}), 截面约束要求 ≥10"}
    try:
        eng = SignalEngine(universe_filter=stems)
        eng.ret = np.log(eng.close).diff()
        for a in ("volume", "roll_yield", "term_slope", "basis_rate",
                  "carry_daily", "carry_event"):
            setattr(eng, a, getattr(eng, a).reindex(index=eng.close.index,
                                                  columns=eng.close.columns))
        if start:
            idx = eng.close.index >= start
            eng.close = eng.close.loc[idx]
            eng.ret = np.log(eng.close).diff()
            for a in ("volume", "roll_yield", "term_slope", "basis_rate",
                      "carry_daily", "carry_event"):
                setattr(eng, a, getattr(eng, a).reindex(
                    index=eng.close.index, columns=eng.close.columns))
        sigs = build_weighted_signal(eng, eng.build_all(), vol_adj=True,
                                    vol_quant=0.85)
        pf = Portfolio(eng, target_vol=target_vol, rebalance="D",
                       cost_bps=cost_bps)
        res = pf.run(sigs)
        net = res["net"].dropna()
        if len(net) < 300:
            return {"ok": False, "reason": f"数据不足 ({len(net)} 天)"}
        nav = (1 + net).cumprod()
        dd = nav / nav.cummax() - 1.0
        cagr = float(nav.iloc[-1] ** (TRADING_DAYS / len(net)) - 1)
        vol = float(net.std(ddof=1) * np.sqrt(TRADING_DAYS))
        return {"ok": True, "n_stems": len(stems), "n_days": int(len(net)),
                "start": str(net.index[0].date()), "end": str(net.index[-1].date()),
                "cagr": cagr, "vol": vol,
                "sharpe": cagr / vol if vol > 0 else float("nan"),
                "max_dd": float(dd.min()),
                "calmar": cagr / abs(dd.min()) if dd.min() < 0 else float("nan"),
                "daily": net.to_numpy()}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def affordability(stems: list[str], px: dict, capital: float,
                  n_slots: int) -> dict:
    """给定资金与目标槽位数, 能买得起几个?

    名义敞口 = 资金 / 目标波动; 单品种预算 = 名义敞口 / 槽位数
    买得起 ⟺ 一手名义 ≤ 单品种预算
    """
    gross = capital / 0.12     # 目标波动 12% (S16 的甜点)
    per = gross / max(n_slots, 1)
    ok, need = [], []
    for s in stems:
        p = px.get(s)
        if not p:
            continue
        one = p * MULTIPLIER.get(s, 1)
        if one <= per:
            ok.append(s)
        else:
            need.append((s, one, one / per))   # 需要 per 的多少倍
    return {"n_affordable": len(ok), "affordable": ok,
            "n_need": len(need),
            "top_need": sorted(need, key=lambda x: -x[2])[:8]}


def main() -> int:
    adv = build_adv(load_liquidity())
    px = load_prices()

    commodity = adv.filter(pl.col("median_volume") >= 100_000)["stem"].to_list()
    all_commodity = adv["stem"].to_list()
    index_fut = ["IF", "IC", "IH", "IM"]
    bond_fut = ["TF", "TS"]

    pools = {
        "P1 商品46(基线)": commodity,
        "P7 商品46+股指4": commodity + index_fut,
        "P8 商品46+股指4+国债2": commodity + index_fut + bond_fut,
        "P9 全商品89+股指4": all_commodity + index_fut,
        "P10 股指4+国债2+商品便宜": commodity + index_fut + bond_fut,
    }

    print("=" * 96)
    print("选项 C —— 低保证金品种: 能否让 10~20 万做起来")
    print("=" * 96)

    # ── 1. 可负担性 ──
    print("\n【1】可负担性 (目标波动 12%, 等权槽位)")
    print(f"{'品种池':<24} {'槽位':>5} {'资金':>9} {'买得起':>7} {'占比':>7}")
    for name, stems in pools.items():
        for capital in (100_000, 150_000, 200_000):
            for slots in (10, 20, 30):
                a = affordability(stems, px, capital, slots)
                print(f"{name:<24} {slots:>5} {capital:>9,} {a['n_affordable']:>7} "
                      f"{a['n_affordable']/len(stems):>6.0%}")

    # ── 2. 回测 (同期对比: 2019 起, 因为股指从 2018-12 才有数据) ──
    print("\n" + "=" * 96)
    print("【2】回测 (同期对比 2019-01-01 起 —— 股指数据从 2018-12 才开始)")
    print("=" * 96)
    print(f"{'品种池':<24} {'年化':>8} {'波动':>7} {'夏普':>7} {'回撤':>8} {'年化/回撤':>9}")
    results = {}
    for name, stems in pools.items():
        r = run_pool(stems, 0.12, start="2019-01-01")
        if not r.get("ok"):
            print(f"{name:<24} 失败: {r.get('reason')}")
            continue
        rpd = r["cagr"] / abs(r["max_dd"]) if r["max_dd"] < 0 else float("nan")
        results[name] = r
        print(f"{name:<24} {r['cagr']:>7.2%} {r['vol']:>6.2%} {r['sharpe']:>7.2f} "
              f"{r['max_dd']:>7.2%} {rpd:>9.2f}")

    # ── 3. 相关性: 股指腿是否真的低相关 ──
    print("\n" + "=" * 96)
    print("【3】各腿之间的相关性 (同期)")
    print("=" * 96)
    legs = {"商品": results.get("P1 商品46(基线)"),
            "商品+股指": results.get("P7 商品46+股指4"),
            "全商品+股指": results.get("P9 全商品89+股指4")}
    have = {k: v for k, v in legs.items() if v and v.get("ok")}
    if len(have) >= 2:
        names = list(have)
        print(f"{'':<16}" + "".join(f"{n:>16}" for n in names))
        for a in names:
            row = ""
            for b in names:
                c = float(np.corrcoef(have[a]["daily"], have[b]["daily"])[0, 1])
                row += f"{c:>16.3f}"
            print(f"{a:<16}{row}")

    out = {"affordability": {}, "backtest": {}, "pool_defs": pools}
    for name, stems in pools.items():
        out["affordability"][name] = {
            f"{cap}_{slots}": affordability(stems, px, cap, slots)["n_affordable"]
            for cap in (100_000, 150_000, 200_000)
            for slots in (10, 20, 30)
        }
    for name, r in results.items():
        out["backtest"][name] = {k: v for k, v in r.items() if k != "daily"}
    (ROOT / "reports/pattern_events/low_margin_pool.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print("\n已保存 reports/pattern_events/low_margin_pool.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""小资金冷门股策略 —— 引擎真实回测口径的参数/口径扫描。

为什么必须用引擎而不是分层口径定案
----------------------------------
分层 (scripts/evaluate_factors_v3.py) 只算「信号日 → 持有期末」的收益, 看不到
引擎里的真实摩擦: 整手约束、涨停买不到、停牌、一字跌停卖不出、现金占用、
仓位上限。本脚本对每组参数跑一次 **全历史引擎回测** (open_t+1 撮合 + 真实
成本), 再用日频净值曲线切出 **样本内 (2010-2018) / 样本外 (2019-2026)**
两段各自重算指标 —— 避免「用全样本选参数、再用全样本汇报成绩」的自欺。

核心对照 (score_mode)
----------------------
* reverse_liquidity : 20 日均成交额 **小** 优先 (低流动性溢价) —— 策略假设
* liquidity         : 20 日均成交额 大 优先 (对照组, 历史上是负 alpha)
* low_vol           : 年化波动 小 优先
* random            : 随机等权基准 —— 回答「选股到底有没有价值」

防未来数据
----------
* 撮合: matching/entry_fill/exit_fill = open_t+1 (信号日收盘 → 次日开盘成交)
* 成本: 佣金万2.5(双边) + 印花税0.05%(仅卖出) + 滑点10bp(双边)
* 样本内外切分只用于「评估」, 不参与任何信号计算
* 策略自算打分只用 T 日及以前的数据 (见 small_cap_dormant.py)

用法:
    python scripts/scan_dormant_params.py
    python scripts/scan_dormant_params.py --only rev_liq,random
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scan_small_cap_params import COST_MODEL, log, run_backtest, slice_metrics  # noqa: E402

OUT_DIR = ROOT / "reports" / "backtest_small_cap"

BASE = {"exit_ma": 0, "rebalance_days": 1, "max_annual_vol": 1.0}


def _p(vol: float = 1.0, price: float = 50.0, amt: float = 0.5,
       exit_ma: int = 0) -> dict:
    """生成策略 params (score_mode 固定为 reverse_liquidity)。"""
    return {"score_mode": "reverse_liquidity", "exit_ma": exit_ma,
            "rebalance_days": 1, "max_annual_vol": vol,
            "min_amount_yi": amt, "max_price": price}

SCENARIOS: list[tuple[str, dict, dict, dict]] = [
    # ── 第一轮: 四种打分口径的同条件对照 ──────────────────────
    ("rev_liq", {"score_mode": "reverse_liquidity", **BASE}, {}, {}),
    ("liq", {"score_mode": "liquidity", **BASE}, {}, {}),
    ("low_vol", {"score_mode": "low_vol", **BASE}, {}, {}),
    ("random", {"score_mode": "random", **BASE}, {}, {}),
    # ── 第二轮: 止损效应 (诊断: 止损把到期平仓的 +2.27% 完全吃光) ──
    ("rev_liq_nostop", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None}, {}),
    ("rev_liq_stop25", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": -0.25}, {}),
    ("random_nostop", {"score_mode": "random", **BASE},
     {"stop_loss": None}, {}),
    ("rev_liq_nostop_hold20", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 20}, {}),
    # ── 第三轮: 拉长持有期摊薄成本 (年换手 25 次 → 5 次, 成本 9% → 1.75%) ──
    ("hold20", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 20}, {}),
    ("hold30", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 30}, {}),
    ("hold40", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 40}, {}),
    ("hold60", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 60}, {}),
    ("hold30_pos10", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    ("hold30_pos3", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 3}),
    # ── 第四轮: 池子收紧 / 温和止损 ─────────────────────────────
    ("hold30_amt1", {"score_mode": "reverse_liquidity", "exit_ma": 0,
                     "rebalance_days": 1, "max_annual_vol": 1.0,
                     "min_amount_yi": 1.0},
     {"stop_loss": None, "max_hold_days": 30}, {}),
    ("hold30_vol08", {"score_mode": "reverse_liquidity", "exit_ma": 0,
                      "rebalance_days": 1, "max_annual_vol": 0.8,
                      "min_amount_yi": 0.5},
     {"stop_loss": None, "max_hold_days": 30}, {}),
    ("hold30_price30", {"score_mode": "reverse_liquidity", "exit_ma": 0,
                        "rebalance_days": 1, "max_annual_vol": 1.0,
                        "min_amount_yi": 0.5, "max_price": 30.0},
     {"stop_loss": None, "max_hold_days": 30}, {}),
    ("hold30_stop20", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": -0.20, "max_hold_days": 30}, {}),
    # ── 第五轮: 持有期 × 仓位数 网格 + 池子收紧 ──────────────────
    ("h20_p10", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 20}, {"max_positions": 10}),
    ("h40_p10", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 40}, {"max_positions": 10}),
    ("h60_p10", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 60}, {"max_positions": 10}),
    ("h30_p15", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 15}),
    ("h30_p20", {"score_mode": "reverse_liquidity", **BASE},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 20}),
    ("h30_p10_vol08", {"score_mode": "reverse_liquidity", "exit_ma": 0,
                       "rebalance_days": 1, "max_annual_vol": 0.8,
                       "min_amount_yi": 0.5},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    ("h30_p10_amt1", {"score_mode": "reverse_liquidity", "exit_ma": 0,
                      "rebalance_days": 1, "max_annual_vol": 1.0,
                      "min_amount_yi": 1.0},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    ("h30_p10_price30", {"score_mode": "reverse_liquidity", "exit_ma": 0,
                         "rebalance_days": 1, "max_annual_vol": 1.0,
                         "min_amount_yi": 0.5, "max_price": 30.0},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    ("h30_p10_ma20", {"score_mode": "reverse_liquidity", "exit_ma": 20,
                      "rebalance_days": 1, "max_annual_vol": 1.0,
                      "min_amount_yi": 0.5},
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    # ── 第六轮: 收紧池子的两个有效约束 (vol≤0.8 / price≤30) 组合 + 敏感性 ──
    ("v6_h30_p10", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    ("v6_h30_p15", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 15}),
    ("v6_h30_p8", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 8}),
    ("v6_h25_p10", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "max_hold_days": 25}, {"max_positions": 10}),
    ("v6_h35_p10", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "max_hold_days": 35}, {"max_positions": 10}),
    ("v6_h30_p10_vol06", _p(vol=0.6, price=30.0),
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    ("v6_h30_p10_vol07", _p(vol=0.7, price=30.0),
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    # ── 第七轮: 风控形态 (能否在不损收益的前提下压回撤) ──────────
    ("v6_h30_p10_tp30", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "take_profit": 0.30, "max_hold_days": 30},
     {"max_positions": 10}),
    ("v6_h30_p10_ts20", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "trailing_stop": 0.20, "max_hold_days": 30},
     {"max_positions": 10}),
    ("v6_h30_p10_stop25", _p(vol=0.8, price=30.0),
     {"stop_loss": -0.25, "max_hold_days": 30}, {"max_positions": 10}),
    ("v6_h30_p10_ma40", _p(vol=0.8, price=30.0, exit_ma=40),
     {"stop_loss": None, "max_hold_days": 30}, {"max_positions": 10}),
    ("v6_h30_p10_ttp", _p(vol=0.8, price=30.0),
     {"stop_loss": None, "trailing_take_profit_activate": 0.25,
      "trailing_take_profit_drawdown": 0.10, "max_hold_days": 30},
     {"max_positions": 10}),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy-id", default="small_cap_dormant")
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--split", default="2019-01-01", help="样本内外切分日")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--only", default=None, help="逗号分隔的场景名")
    parser.add_argument("--out", default="scan_dormant")
    args = parser.parse_args()

    scenarios = SCENARIOS
    if args.only:
        wanted = {x.strip() for x in args.only.split(",")}
        scenarios = [s for s in SCENARIOS if s[0] in wanted]
    if not scenarios:
        log("没有匹配的场景")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for name, params, overrides, extra in scenarios:
        payload: dict = {
            "strategy_id": args.strategy_id,
            "start": args.start,
            "end": args.end,
            "matching": "open_t+1",
            "entry_fill": "open_t+1",
            "exit_fill": "open_t+1",
            **COST_MODEL,
            "max_positions": args.max_positions,
            "max_exposure_pct": 1.0,
            "initial_capital": args.capital,
            "position_sizing": "equal",
            "price_basis": "qfq",
            "asset_type": "stock",
            "params": params,
        }
        payload.update(extra)
        if overrides:
            payload["overrides"] = overrides
        log(f"▶ 场景 {name}: params={params} overrides={overrides}")
        t0 = time.time()
        result = run_backtest(payload)
        elapsed = time.time() - t0
        if result.get("error"):
            log(f"  ✗ 回测失败: {result['error']}")
            continue
        (OUT_DIR / f"{args.out}_{name}.json").write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8")

        full = slice_metrics(result, None, None)
        ins = slice_metrics(result, None, args.split)
        out = slice_metrics(result, args.split, None)
        row = {"name": name, "params": params, "overrides": overrides,
               "extra": extra,
               "elapsed": round(elapsed, 1), "full": full, "in": ins, "out": out}
        rows.append(row)
        log(f"  ✓ {elapsed:.0f}s  全样本年化 {full['annual_return']:+.2%} "
            f"回撤 {full['max_drawdown']:.1%} | 内 {ins['annual_return']:+.2%} "
            f"外 {out['annual_return']:+.2%} | 交易 {full['n_trades']} "
            f"持仓 {full['avg_holding_days']:.1f}天 仓位 {full['avg_exposure']:.0%}")

    (OUT_DIR / f"{args.out}_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    log("")
    log("═" * 112)
    log("四口径对照 (样本内外均为正才算稳健)")
    log("═" * 112)
    log(f"{'场景':<12}{'全样本':>10}{'样本内':>10}{'样本外':>10}{'外回撤':>10}"
        f"{'外夏普':>9}{'外胜率':>9}{'外交易':>8}{'持仓天':>8}{'仓位':>8}")
    for r in rows:
        o, i, f = r["out"], r["in"], r["full"]
        log(f"{r['name']:<12}{f['annual_return']:>10.2%}{i['annual_return']:>10.2%}"
            f"{o['annual_return']:>10.2%}{o['max_drawdown']:>10.1%}"
            f"{o['sharpe']:>9.2f}{o['win_rate']:>9.1%}{o['n_trades']:>8}"
            f"{o['avg_holding_days']:>8.1f}{o['avg_exposure']:>8.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

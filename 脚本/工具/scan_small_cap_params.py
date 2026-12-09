#!/usr/bin/env python3
"""小资金策略参数扫描 (TSP 引擎真实回测口径)。

为什么不用因子分层口径直接定参数
--------------------------------
因子分层 (脚本/工具/analyze_factor_layers2.py) 用来 **选因子**; 但最终参数
(调仓周期 / 离场方式 / 波动上限 / 成本) 必须由 **引擎真实撮合** 决定 ——
引擎里还有整手约束、涨停买不到、现金占用、仓位上限、止损跳空等真实摩擦,
分层口径看不到这些。

本脚本对每组参数跑一次全历史回测 (open_t+1 撮合 + 真实成本), 然后用
日频净值曲线切出 **样本内 (2010-2018) / 样本外 (2019-2026)** 两段各自
重算指标 —— 避免「用全样本选参数、再用全样本汇报成绩」的自欺。

防未来数据
----------
* 撮合: matching/entry_fill/exit_fill = open_t+1 (信号日收盘 → 次日开盘成交)
* 成本: 佣金万2.5(双边) + 印花税0.05%(仅卖出) + 滑点10bp(双边)
* 样本内外切分只用于「评估」, 不参与任何信号计算

用法:
    python 脚本/工具/scan_small_cap_params.py
    python 脚本/工具/scan_small_cap_params.py --strategy-id small_cap_liquidity
    python 脚本/工具/scan_small_cap_params.py --only base,vol06
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
OUT_DIR = ROOT / "reports" / "backtest_small_cap"
BASE_URL = "http://127.0.0.1:3018"

COST_MODEL = {
    "commission_pct": 0.00025,
    "stamp_tax_pct": 0.0005,
    "slippage_bps": 10.0,
}

TRADING_DAYS = 252

# ── 参数场景 ────────────────────────────────────────────────────────────
# 每个场景 = (名称, params, overrides)
# overrides 用于覆盖 scoring 权重 / stop_loss / max_hold_days (引擎级常量
# 写在策略模块里, 这里用 overrides 覆盖便于对比)。
SCENARIOS: list[tuple[str, dict, dict]] = [
    ("base", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 1.0}, {}),
    ("rebal20", {"exit_ma": 0, "rebalance_days": 20, "max_annual_vol": 1.0}, {}),
    ("rebal5", {"exit_ma": 0, "rebalance_days": 5, "max_annual_vol": 1.0}, {}),
    ("rebal1", {"exit_ma": 0, "rebalance_days": 1, "max_annual_vol": 1.0}, {}),
    ("ma20_rebal10", {"exit_ma": 20, "rebalance_days": 10, "max_annual_vol": 1.0}, {}),
    ("vol06", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 0.6}, {}),
    ("vol08", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 0.8}, {}),
    ("amt02", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 1.0, "min_amount_yi": 0.2}, {}),
    ("amt10", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 1.0, "min_amount_yi": 1.0}, {}),
    ("price30", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 1.0, "max_price": 30.0}, {}),
    ("score_amt_only", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 1.0},
     {"scoring": {"amount_mean_20d": 1.0}, "scoring_replace": True}),
    ("score_amt3", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 1.0},
     {"scoring": {"amount_mean_20d": 3.0, "amount_ratio_5d": 1.0}, "scoring_replace": True}),
    ("score_amt_lowvol", {"exit_ma": 0, "rebalance_days": 10, "max_annual_vol": 1.0},
     {"scoring": {"amount_mean_20d": 2.0, "annual_vol_20d": 1.0}, "scoring_replace": True,
      "scoring_directions": {"annual_vol_20d": "low"}}),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def run_backtest(payload: dict, timeout: int = 3600) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/api/backtest/strategy/run",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"后端不可达 ({BASE_URL}): {exc}") from exc


def slice_metrics(result: dict, start: str | None, end: str | None) -> dict:
    """从日频净值曲线切区间重算指标。

    区间起点净值取「切分点之前最后一个交易日」的市值 —— 样本外的收益
    不能把样本内累积的浮盈算进来。
    """
    curve = result.get("equity_curve") or []
    if not curve:
        return {}
    lo = date.fromisoformat(start) if start else None
    hi = date.fromisoformat(end) if end else None

    inside = [p for p in curve
              if (lo is None or date.fromisoformat(p["date"]) >= lo)
              and (hi is None or date.fromisoformat(p["date"]) <= hi)]
    if not inside:
        return {}

    # 起点基准 = 区间前一日的市值
    base_value = curve[0]["value"]
    for p in curve:
        if lo is not None and date.fromisoformat(p["date"]) < lo:
            base_value = p["value"]
        else:
            break

    values = [p["value"] for p in inside]
    final_value = values[-1]
    total_ret = final_value / base_value - 1.0 if base_value else 0.0
    n_days = len(inside)
    years = n_days / TRADING_DAYS
    annual = (1.0 + total_ret) ** (1.0 / years) - 1.0 if years > 0 and total_ret > -1 else -1.0

    # 最大回撤
    peak = values[0]
    max_dd = 0.0
    for v in values:
        peak = max(peak, v)
        if peak > 0:
            max_dd = min(max_dd, v / peak - 1.0)

    # 日收益夏普
    rets = []
    for a, b in zip(values, values[1:]):
        if a > 0:
            rets.append(b / a - 1.0)
    if len(rets) > 2:
        mean = sum(rets) / len(rets)
        var = sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)
        sharpe = mean / math.sqrt(var) * math.sqrt(TRADING_DAYS) if var > 0 else 0.0
    else:
        sharpe = 0.0

    exposure = sum(p.get("exposure", 0.0) for p in inside) / n_days

    # 交易统计 (按离场日落在区间内统计)
    trades = [t for t in result.get("trades", [])
              if (lo is None or date.fromisoformat(t["exit_date"]) >= lo)
              and (hi is None or date.fromisoformat(t["exit_date"]) <= hi)]
    n_trades = len(trades)
    if n_trades:
        wins = [t for t in trades if t.get("pnl_pct", 0) > 0]
        win_rate = len(wins) / n_trades
        avg_hold = sum(t.get("duration", 0) for t in trades) / n_trades
        gross_win = sum(t.get("pnl_amount", 0.0) for t in wins)
        gross_loss = abs(sum(t.get("pnl_amount", 0.0) for t in trades if t.get("pnl_pct", 0) <= 0))
        profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")
        avg_pnl = sum(t.get("pnl_pct", 0.0) for t in trades) / n_trades
    else:
        win_rate = avg_hold = profit_factor = avg_pnl = 0.0

    return {
        "days": n_days,
        "total_return": total_ret,
        "annual_return": annual,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_pnl": avg_pnl,
        "avg_holding_days": avg_hold,
        "avg_exposure": exposure,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy-id", default="small_cap_liquidity")
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--split", default="2019-01-01", help="样本内外切分日")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--only", default=None, help="逗号分隔的场景名")
    parser.add_argument("--out", default="scan_small_cap")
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

    for name, params, overrides in scenarios:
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
        row = {
            "name": name, "params": params, "overrides": overrides,
            "elapsed": round(elapsed, 1),
            "full": full, "in": ins, "out": out,
        }
        rows.append(row)
        log(f"  ✓ {elapsed:.0f}s  全样本年化 {full['annual_return']:+.2%} "
            f"回撤 {full['max_drawdown']:.1%} | 内 {ins['annual_return']:+.2%} "
            f"外 {out['annual_return']:+.2%} | 交易 {full['n_trades']} "
            f"持仓 {full['avg_holding_days']:.1f}天 仓位 {full['avg_exposure']:.0%}")

    (OUT_DIR / f"{args.out}_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    log("")
    log("═" * 108)
    log("按「样本外年化」排序 (样本外 > 0 且样本内也 > 0 才算稳健)")
    log("═" * 108)
    header = (f"{'场景':<18}{'内年化':>10}{'外年化':>10}{'外回撤':>10}{'外夏普':>9}"
              f"{'外胜率':>9}{'外交易':>8}{'持仓天':>8}{'仓位':>8}")
    log(header)
    for r in sorted(rows, key=lambda x: -x["out"]["annual_return"]):
        o = r["out"]
        log(f"{r['name']:<18}{r['in']['annual_return']:>10.2%}{o['annual_return']:>10.2%}"
            f"{o['max_drawdown']:>10.1%}{o['sharpe']:>9.2f}{o['win_rate']:>9.1%}"
            f"{o['n_trades']:>8}{o['avg_holding_days']:>8.1f}{o['avg_exposure']:>8.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

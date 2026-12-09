"""小资金策略回测驱动脚本。

调用 TSP 后端 `/api/backtest/strategy/run` 做日线全历史回测, 落盘原始 JSON,
并打印关键绩效指标。

口径 (小资金 10 万级):
  - 撮合: open_t+1 (信号日 t 收盘出信号 → t+1 开盘成交) —— 防未来数据
  - 成本: 佣金 0.025%(双边) + 印花税 0.05%(仅卖出) + 滑点 10bp(双边)
  - 仓位: 10 万本金, 最多 5 只, 等权

用法:
    python 脚本/工具/run_small_cap_backtest.py --tag full --start 2010-01-04 --end 2026-11-30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
OUT_DIR = ROOT / "reports" / "backtest_small_cap"
BASE_URL = "http://127.0.0.1:3018"

# 小资金 10 万级默认成本模型 (A 股实际费率)
COST_MODEL = {
    "commission_pct": 0.00025,   # 佣金 万2.5, 双边
    "stamp_tax_pct": 0.0005,     # 印花税 千分之0.5, 仅卖出
    "slippage_bps": 10.0,        # 滑点 10bp, 双边
}

METRIC_ORDER = [
    "total_return", "annual_return", "max_drawdown", "sharpe", "sortino",
    "calmar", "win_rate", "profit_factor", "n_trades", "avg_pnl",
    "avg_win", "avg_loss", "best_pnl", "worst_pnl", "median_pnl",
    "avg_holding_days", "final_equity", "initial_capital",
    "avg_exposure", "max_exposure",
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


def print_stats(stats: dict) -> None:
    log("─" * 52)
    log(f"{'指标':<22}{'数值'}")
    log("─" * 52)
    for key in METRIC_ORDER:
        if key in stats:
            value = stats[key]
            if isinstance(value, float):
                shown = f"{value:.4f}"
            else:
                shown = str(value)
            log(f"{key:<22}{shown}")
    extra = [k for k in stats if k not in METRIC_ORDER and not k.startswith("_")]
    if extra:
        log("─" * 52)
        log("其它: " + ", ".join(f"{k}={stats[k]}" for k in extra if stats[k] is not None))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy-id", default="small_cap_trend")
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--params", default=None, help="JSON 字符串: 策略参数覆盖")
    parser.add_argument("--tag", default="full")
    parser.add_argument("--matching", default="open_t+1", choices=["open_t+1", "close_t"])
    args = parser.parse_args()

    payload: dict = {
        "strategy_id": args.strategy_id,
        "start": args.start,
        "end": args.end,
        "matching": args.matching,
        "entry_fill": args.matching,
        "exit_fill": args.matching,
        **COST_MODEL,
        "max_positions": args.max_positions,
        "max_exposure_pct": 1.0,
        "initial_capital": args.capital,
        "position_sizing": "equal",
        "price_basis": "qfq",
        "asset_type": "stock",
    }
    if args.params:
        payload["params"] = json.loads(args.params)

    log(f"回测请求: {args.strategy_id} {args.start}~{args.end} "
        f"本金 {args.capital:,.0f} 仓位 {args.max_positions} 撮合 {args.matching}")
    t0 = time.time()
    result = run_backtest(payload)
    log(f"耗时 {time.time() - t0:.1f}s")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.tag}.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"原始结果: {out_path}")

    if result.get("error"):
        log(f"回测失败: {result['error']}")
        return 1

    stats = result.get("stats", {})
    print_stats(stats)

    trades = result.get("trades", [])
    if trades:
        exits: dict[str, int] = {}
        for t in trades:
            reason = t.get("exit_reason") or "unknown"
            exits[reason] = exits.get(reason, 0) + 1
        log("─" * 52)
        log("离场原因分布: " + ", ".join(f"{k}={v}" for k, v in sorted(exits.items(), key=lambda kv: -kv[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main())

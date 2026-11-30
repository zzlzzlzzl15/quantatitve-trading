#!/usr/bin/env python3
"""全部策略横向对比 —— 同一口径 (10 万本金 / open_t+1 / 相同成本) 跑一遍。

为什么需要
----------
策略清单里的 28 个策略各自的止损、持有期、打分权重都不同, 只有放到**同一个
回测口径**下, 才能回答「10 万元小资金账户该选哪个」。本脚本对每个策略:

  1. 拉取完整元信息 (id / 名称 / 描述 / 标签 / 参数 / 打分) 存档
  2. 用**它自己设计的**风控参数跑一次全历史引擎回测 (不强行统一, 否则
     等于把每个策略改成同一个东西, 对比就没有意义了)
  3. 统一口径: 初始资金 10 万 / max_positions=10 / open_t+1 撮合 /
     佣金万2.5(双边) + 印花税0.05% + 滑点10bp(双边)
  4. 切出 样本内 (2010-2018) / 样本外 (2019-2026) 两段各自重算指标

用法:
    python scripts/bench_all_strategies.py
    python scripts/bench_all_strategies.py --only small_cap_dormant,trend_breakout
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scan_small_cap_params import COST_MODEL, log, run_backtest, slice_metrics  # noqa: E402

OUT_DIR = ROOT / "reports" / "backtest_strategies"
BASE_URL = "http://127.0.0.1:3018"


def fetch_strategies() -> list[dict]:
    with urllib.request.urlopen(f"{BASE_URL}/api/strategies", timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["strategies"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-04")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--split", default="2019-01-01")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--max-positions", type=int, default=10)
    parser.add_argument("--only", default=None)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    strategies = fetch_strategies()
    if args.only:
        wanted = {x.strip() for x in args.only.split(",")}
        strategies = [s for s in strategies if s["id"] in wanted]
    log(f"待测策略 {len(strategies)} 个")

    # 存档完整元信息 (报告要用的「有哪些策略、适用场景」)
    (OUT_DIR / "strategies_meta.json").write_text(
        json.dumps(strategies, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: list[dict] = []
    for s in strategies:
        sid = s["id"]
        payload: dict = {
            "strategy_id": sid,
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
        }
        log(f"▶ {sid}  ({s.get('name')})")
        t0 = time.time()
        try:
            result = run_backtest(payload, timeout=args.timeout)
        except SystemExit as exc:
            log(f"  ✗ {exc}")
            rows.append({"id": sid, "name": s.get("name"), "error": str(exc)})
            continue
        elapsed = time.time() - t0
        if result.get("error"):
            log(f"  ✗ 回测失败: {result['error']}")
            rows.append({"id": sid, "name": s.get("name"), "error": result["error"]})
            continue
        (OUT_DIR / f"{sid}.json").write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8")

        full = slice_metrics(result, None, None)
        ins = slice_metrics(result, None, args.split)
        out = slice_metrics(result, args.split, None)
        row = {"id": sid, "name": s.get("name"), "tags": s.get("tags", []),
               "elapsed": round(elapsed, 1), "full": full, "in": ins, "out": out}
        rows.append(row)
        log(f"  ✓ {elapsed:.0f}s  全样本 {full['annual_return']:+.2%} "
            f"回撤 {full['max_drawdown']:.1%} | 内 {ins['annual_return']:+.2%} "
            f"外 {out['annual_return']:+.2%} | 交易 {full['n_trades']} "
            f"持仓 {full['avg_holding_days']:.0f}天 仓位 {full['avg_exposure']:.0%}")

    (OUT_DIR / "bench_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = [r for r in rows if "error" not in r]
    log("")
    log("═" * 122)
    log(f"28 策略横向对比 (10 万本金 / open_t+1 / 相同成本 / 样本内<{args.split})")
    log("═" * 122)
    log(f"{'策略':<26}{'名称':<16}{'全样本':>9}{'样本内':>9}{'样本外':>9}"
        f"{'外回撤':>9}{'外夏普':>8}{'外胜率':>8}{'交易':>7}{'持仓天':>8}{'仓位':>7}")
    for r in sorted(ok, key=lambda x: -x["out"]["annual_return"]):
        o, i, f = r["out"], r["in"], r["full"]
        log(f"{r['id']:<26}{str(r['name'])[:14]:<16}{f['annual_return']:>9.2%}"
            f"{i['annual_return']:>9.2%}{o['annual_return']:>9.2%}"
            f"{o['max_drawdown']:>9.1%}{o['sharpe']:>8.2f}{o['win_rate']:>8.1%}"
            f"{o['n_trades']:>7}{o['avg_holding_days']:>8.1f}{o['avg_exposure']:>7.0%}")
    failed = [r for r in rows if "error" in r]
    if failed:
        log("")
        log(f"失败 {len(failed)} 个: " + ", ".join(f"{r['id']}({r['error'][:40]})"
                                                 for r in failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())

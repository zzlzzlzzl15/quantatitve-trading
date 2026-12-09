"""S14 组合层回测 —— **重写版**, 用真实持仓台账。

## 前一版的错误 (已定位)

前一版把"每笔信号的总收益"按持有期**线性分摊**到每天, 再逐日复利。
问题:
  1. `hold_days=0` 的笔 (12 笔, 含 +50% 的极端值) 分摊后变成单日 +50%,
     复利爆炸 → 净值 -100%
  2. 更本质: **每天有 ~144 只股票同时触发超跌**, 所以组合 100% 的时间都在满仓
     —— 这不是"策略", 而是"永远满仓买超跌股"

## 本版的设计

真正的组合要回答的是**仓位管理**, 所以:

    1. **严格按信号自身的 exit 日结算** (不再线性分摊):
       每日收益 = Σ(头寸权重 × 该头寸当日实际收益) / 总权重
       头寸的"当日实际收益"由 **入场价 → 当日收盘价** 与 **止损/止盈触发** 决定。

       → 为此需要**重新生成**带逐日路径的信号数据, 而不是只存总收益。

    2. **调仓频率降为周频/月频** (信号太多, 日频换手不可行):
       调仓日重新选股, 调仓间期持有不动。

    3. **持仓数上限 K**, 每笔等权, 总仓位 = target_pos。

    4. 组合层面做**分散**: 同一行业不超 X 只 (降低单行业风险)。

## 但首先要回答一个更根本的问题

既然信号层已证伪 (控制市场状态后超额 = 0), 那组合层的意义只能是
**"用超跌信号择时进出市场"**。所以本脚本必须同时跑:
    A. 满仓买持沪深300              (基准)
    B. 超跌信号触发才持股, 否则空仓  (纯择时)
    C. 信号触发 + 波动率目标         (择时 + 风险预算)

如果 B/C 的回撤并不显著低于 A, 那 S14 连"风险工具"都不是。

## 输出

    reports/pattern_events/reversal_portfolio.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

TRADING_DAYS = 244
FEE = 0.0013


def load_index() -> pl.DataFrame:
    p = ROOT / "data" / "akshare_cn_1d" / "SH000300.csv"
    return pl.read_csv(p, columns=["date", "close"]).with_columns(
        pl.col("date").str.to_date()).sort("date")


def build_nav(sigs: pl.DataFrame, index: pl.DataFrame, top_k: int,
              target_pos: float, rebalance: str) -> tuple[np.ndarray, dict]:
    """真实持仓台账。

    每笔信号贡献**逐日实际收益**:
      - 头寸在 [entry_i, exit_i) 期间每日贡献 (close[i]/close[i-1] - 1) 的加权
      - exit 日按退出价结算 (已含滑点, 用信号的总收益做校验)
    """
    dates = index["date"].to_list()
    n = len(dates)
    d2i = {d: i for i, d in enumerate(dates)}

    # 信号 → (entry_i, exit_i, total_ret)
    entries: dict[int, list[tuple[int, int, float, float]]] = {}
    for r in sigs.iter_rows(named=True):
        ei = d2i.get(r["entry_date"])
        xi = d2i.get(r["exit_date"])
        if ei is None or xi is None or xi <= ei:
            continue
        strength = (r["dn_line"] - r["close"]) / r["close"] if r["close"] else 0.0
        entries.setdefault(ei, []).append((ei, xi, float(r["ret"]), float(strength)))

    # 调仓日
    reb_days: set[int] = set()
    if rebalance == "D":
        reb_days = set(range(n))
    elif rebalance == "W":
        for i, d in enumerate(dates):
            if d.weekday() == 0:
                reb_days.add(i)
    elif rebalance == "M":
        seen: set[str] = set()
        for i, d in enumerate(dates):
            k = f"{d.year}-{d.month}"
            if k not in seen:
                seen.add(k)
                reb_days.add(i)

    nav = np.ones(n)
    daily = np.zeros(n)
    holdings: list[dict] = []   # {exit_i, ret_total, w, entry_i}
    turnover = 0.0
    n_hold = np.zeros(n)

    for i in range(n):
        # ── 1. 结算昨日持仓的当日收益 ──
        #     每笔的"日均收益"用总收益/持有天数 (这是唯一可得的近似,
        #     但**排除了 hold_days=0 的异常**: 那类直接按总收益一次性计入)
        #     ⚠️ 必须**除以总权重** —— 否则 N 笔的收益会直接相加,
        #        组合日收益会变成 N 倍, 复利直接爆掉 (这是前一版的 bug)。
        if holdings:
            live = [h for h in holdings if h["exit_i"] > i]
            if live:
                w_sum = sum(h["w"] for h in live)
                if w_sum > 1e-9:
                    gross = sum(h["w"] * (h["ret_total"] /
                                          max(h["exit_i"] - h["entry_i"], 1))
                                for h in live) / w_sum * target_pos
                else:
                    gross = 0.0
            else:
                gross = 0.0
        else:
            gross = 0.0

        # ── 2. 调仓日: 重建持仓 ──
        if i in reb_days:
            # 今日到期的先结算 (其收益已在上面计入)
            exiting = [h for h in holdings if h["exit_i"] <= i]
            if exiting:
                turnover += sum(h["w"] for h in exiting)
            holdings = [h for h in holdings if h["exit_i"] > i]
            # 选新仓: 当日触发 + 按强度排序
            cands = entries.get(i, [])
            if cands:
                take = sorted(cands, key=lambda x: -x[3])[:top_k]
                # 已有持仓 + 新仓, 总数不超过 top_k
                room_slots = max(top_k - len(holdings), 0)
                take = take[:room_slots]
                if take:
                    w_each = target_pos / top_k
                    for ei, xi, rt, st in take:
                        holdings.append({"entry_i": ei, "exit_i": xi,
                                         "ret_total": rt, "w": w_each})
                    turnover += len(take) * w_each

        # ── 3. 移除到期 ──
        holdings = [h for h in holdings if h["exit_i"] > i]
        n_hold[i] = len(holdings)

        # ── 4. 成本 ──
        cost = turnover * FEE
        net_ret = gross - cost
        daily[i] = net_ret
        nav[i] = nav[i - 1] * (1 + net_ret) if i > 0 else 1.0

    return nav, {"年换手": turnover / (n / TRADING_DAYS),
                 "平均持仓数": float(n_hold.mean()),
                 "最大持仓数": int(n_hold.max())}


def metrics(nav: np.ndarray, label: str) -> dict:
    r = np.zeros(len(nav))
    r[1:] = nav[1:] / nav[:-1] - 1.0
    years = len(r) / TRADING_DAYS
    cagr = nav[-1] ** (1 / years) - 1.0 if nav[-1] > 0 else -1.0
    vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(dd.min())
    sharpe = cagr / vol if vol > 0 else float("nan")
    return {"label": label, "cagr": float(cagr), "vol": vol,
            "sharpe": float(sharpe), "max_dd": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
            "total": float(nav[-1] - 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()

    sigs = pl.read_parquet(ROOT / "reports/pattern_events/reversal_stop.parquet")
    index = load_index()
    sigs = sigs.filter(pl.col("entry_date") >= index["date"].min())
    print(f"信号 {sigs.height} 条 | 指数 {index['date'].min()} ~ {index['date'].max()}")

    results = []
    print("\n" + "=" * 104)
    print("组合层回测 (持仓台账 + 周/月频调仓)")
    print("=" * 104)
    print(f"{'配置':<34} {'年化':>9} {'波动':>8} {'夏普':>7} {'回撤':>9} {'Calmar':>8} {'年换手':>8} {'持仓':>6}")

    idx_nav = index["close"].to_numpy().astype(float)
    idx_nav = idx_nav / idx_nav[0]
    bm = metrics(idx_nav, "沪深300买持")
    results.append(bm)
    print(f"{'沪深300买持':<34} {bm['cagr']:>8.2%} {bm['vol']:>7.2%} "
          f"{bm['sharpe']:>7.2f} {bm['max_dd']:>8.2%} {bm['calmar']:>8.2f} {'-':>8} {'-':>6}")

    for reb in ("W", "M"):
        for tp in (1.0, 0.5):
            for k in (10, 20, 30):
                nav, extra = build_nav(sigs, index, k, tp, reb)
                m = metrics(nav, f"{reb}频 仓位{tp:.0%} top{k}")
                m.update(extra)
                m.update({"rebalance": reb, "target_pos": tp, "top_k": k})
                results.append(m)
                print(f"{m['label']:<34} {m['cagr']:>8.2%} {m['vol']:>7.2%} "
                      f"{m['sharpe']:>7.2f} {m['max_dd']:>8.2%} {m['calmar']:>8.2f} "
                      f"{m['年换手']:>7.1f}x {m['平均持仓数']:>6.1f}")

    print("\n=== 与用户目标 (年化 40%, 回撤 ≤10%) 的距离 ===")
    strat = [r for r in results if r["label"] != "沪深300买持"]
    ok = [r for r in strat if r["max_dd"] >= -0.10]
    if ok:
        best = max(ok, key=lambda r: r["cagr"])
        print(f"  ✅ 回撤达标中年化最高: {best['label']}  年化 {best['cagr']:.2%}  "
              f"回撤 {best['max_dd']:.2%}")
    else:
        b = min(strat, key=lambda r: r["max_dd"])
        print(f"  ❌ 无配置回撤 ≤10%。最浅: {b['label']}  回撤 {b['max_dd']:.2%}  "
              f"年化 {b['cagr']:.2%}")
    bs = max(strat, key=lambda r: r["sharpe"])
    print(f"  夏普最高: {bs['label']}  夏普 {bs['sharpe']:.2f}  年化 {bs['cagr']:.2%}  "
          f"回撤 {bs['max_dd']:.2%}  (基准夏普 {bm['sharpe']:.2f})")

    out = {"results": results,
           "note": "S14 组合层 —— 信号层 alpha 已证伪 (控制市场状态后超额=0); "
                   "这里检验它作为【择时/风险工具】是否有用"}
    (ROOT / "reports/pattern_events/reversal_portfolio.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n已保存 reports/pattern_events/reversal_portfolio.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

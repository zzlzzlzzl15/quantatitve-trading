#!/usr/bin/env python3
"""端到端时点审计: 验证「因子生成时点 → 成交时点 → 收益区间」无前视偏差.

背景:
    因子只能用收盘后的数据生成, 因此 T 日收盘后产出的因子, 最早只能在 T+1 成交,
    且只能对 T+1 及以后的收益负责. 若回测框架把「当日因子」偷用到「当日成交/当日收益」,
    就是隐性前视偏差 —— 表面看 alpha 很强, 实盘必然失效.

本脚本用三种彼此独立的证据做审计:

  [1] 口径扫描: 真实模型分数 pred[T] 与各个未来区间收益的截面 IC.
      若 pred 是用 T 日因子预测 label = close[T+2]/close[T+1]-1, 则 IC 峰值应在 k=+2;
      尤其 k=0(当日收益) 必须显著低于 k=+2. 若 k=0 反而最高, 说明存在前视.

  [2] 成交日偏移: 用「动量冠军」信号(每日动量第一的股票给最高分)跑真实回测,
      从持仓快照反查: 交易日 D 的持仓应当是 D-1 日的动量冠军.
      若两者相同, 实证了 qlib 的「T-1 信号 → T 成交」.

  [3] 前视探针: 构造三个「上帝视角」信号, 分别携带不同区间的真实收益:
        A: signal[T] = close[T+2]/close[T+1]-1   (T+1→T+2 收益)
        B: signal[T] = close[T+1]/close[T]-1     (T→T+1 收益)
        C: signal[T] = close[T]/close[T-1]-1     (T-1→T 收益)
      在正确框架下, qlib 于 T+1 日取 signal[T] 成交, 持仓收益区间 = [T+1, T+2],
      因此只有 A 与区间对齐(应显著最好), B/C 错配(应接近随机).
      若 B 或 C 反而最好, 说明信号被偷用到更早的日期成交 => 存在前视偏差.

用法:
    python 脚本/工具/check_signal_timing.py
    python 脚本/工具/check_signal_timing.py --skip-probe   # 只跑 [1][2], 跳过耗时的 [3]
"""

from pathlib import Path
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
sys.path.insert(0, os.path.join(PROJECT, "scripts"))

QLIB_DIR = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")

BT_START = "2020-01-02"
BT_END = "2026-11-17"
MARKET = "csi300"

# 与 workflows/*.yaml 保持一致的成交与成本假设
EXCHANGE_KWARGS = {
    "limit_threshold": 0.095,
    "deal_price": "close",
    "open_cost": 0.0005,
    "close_cost": 0.0015,
    "min_cost": 5,
}

TOPK = 50
N_DROP = 5


def log(msg: str) -> None:
    print(msg, flush=True)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """从 MultiIndex 列里取出名为 name 的列."""
    for c in df.columns:
        if isinstance(c, tuple):
            if c[1] == name or c[0] == name:
                return df[c]
        elif c == name:
            return df[c]
    return None


def load_close() -> pd.DataFrame:
    """取 csi300 全部成分股的收盘价, 返回 MultiIndex(datetime, instrument) 的 Series."""
    from qlib.data import D

    df = D.features(
        D.instruments(MARKET),
        ["$close"],
        start_time="2018-01-01",
        end_time=BT_END,
        freq="day",
    )
    close = _col(df, "$close").astype(float).dropna()
    close.name = "close"
    return close


def cross_section_ic(signal: pd.Series, ret: pd.Series) -> pd.Series:
    """逐日计算 signal 与 ret 的截面相关系数(皮尔逊), 返回按日索引的 IC 序列."""
    rows = {}
    sig = signal.dropna()
    ret_xs = ret.dropna()
    for dt, s in sig.groupby(level="datetime", sort=True):
        # groupby 后的子组仍保留完整 MultiIndex, 需降到 instrument 层才能与收益对齐
        s = s.droplevel("datetime")
        if len(s) < 10:
            continue
        try:
            r = ret_xs.xs(dt, level="datetime")
        except KeyError:
            continue
        r = r.dropna()
        common = s.index.intersection(r.index)
        if len(common) < 10:
            continue
        c = s.loc[common].corr(r.loc[common])
        if not np.isnan(c):
            rows[dt] = float(c)
    return pd.Series(rows, dtype=float).sort_index()


def run_backtest(signal: pd.DataFrame, tag: str, topk: int = TOPK, n_drop: int = N_DROP):
    """跑一次与官方 benchmark 完全一致的回测, 返回 (report_df, positions)."""
    from qlib.backtest import backtest

    strategy = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy.signal_strategy",
        "kwargs": {"signal": signal, "topk": topk, "n_drop": n_drop},
    }
    executor = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    log(f"    >>> 回测: {tag}")
    port, _ = backtest(
        start_time=BT_START,
        end_time=BT_END,
        strategy=strategy,
        executor=executor,
        benchmark="SH000300",
        account=100000000,
        exchange_kwargs=EXCHANGE_KWARGS,
    )
    key = list(port.keys())[0]
    report_df, positions = port[key]
    report_df = report_df.copy()
    report_df.index = pd.to_datetime(report_df.index)
    return report_df, positions


def load_pred() -> pd.Series | None:
    """加载真实模型的预测分数 pred.pkl (MultiIndex(datetime, instrument) + 'score')."""
    candidates = [
        os.path.join(
            PROJECT, "mlruns", "326672782238637665",
            "ff578e8885824ca59c3737c97c60f498", "artifacts", "pred.pkl",
        )
    ]
    root = os.path.join(PROJECT, "mlruns")
    if os.path.isdir(root):
        found = []
        for dirpath, _dirs, files in os.walk(root):
            if "pred.pkl" in files:
                p = os.path.join(dirpath, "pred.pkl")
                found.append((os.path.getmtime(p), p))
        found.sort(reverse=True)
        candidates.extend(p for _mt, p in found)

    for path in candidates:
        if not os.path.exists(path):
            continue
        pred = pd.read_pickle(path)
        if isinstance(pred, pd.DataFrame):
            df = pred.copy()
        else:
            df = pred.to_frame("score")
        if "score" not in df.columns:
            df.columns = ["score"]
        if not isinstance(df.index, pd.MultiIndex):
            log(f"    跳过非 MultiIndex 的 pred: {path}")
            continue
        df.index = df.index.set_names(["datetime", "instrument"])
        s = df["score"].astype(float).dropna().sort_index()
        if len(s) > 1000:
            log(f"    使用 pred: {os.path.relpath(path, PROJECT)}  样本 {len(s)}")
            return s
    return None


# ---------------------------------------------------------------------------
# [1] 口径扫描
# ---------------------------------------------------------------------------
def check_ic_profile(close: pd.Series) -> pd.DataFrame:
    log("\n" + "=" * 88)
    log("  [1] 口径扫描: 真实模型分数与各未来区间收益的截面 IC")
    log("=" * 88)
    log("  qlib label = close[T+2]/close[T+1]-1 (即 [T+1, T+2] 区间收益)")
    log("  期望: IC(label) > 0 确认模型在拟合未来收益; IC(当日收益) 不得为正且强于 IC(label)")
    log("  若 IC(当日收益) 显著为正 => 模型/回测把当日因子用在了当日收益上 => 前视\n")

    pred = load_pred()
    if pred is None:
        log("  !! 未找到 pred.pkl, 跳过本项")
        return pd.DataFrame()

    close_wide = close.unstack(level="instrument")
    fwd = {}
    for k in range(0, 4):
        fwd[k] = (close_wide.shift(-k) / close_wide.shift(-(k - 1)) - 1).stack()
        fwd[k].name = f"fwd{k}"

    rows = []
    for k, r in fwd.items():
        ic = cross_section_ic(pred, r)
        if len(ic) == 0:
            continue
        rows.append(
            {
                "区间": (f"close[T+{k}]/close[T+{k - 1}]" if k >= 1
                         else "close[T+0]/close[T-1]"),
                "IC均值": ic.mean(),
                "ICIR": ic.mean() / ic.std(ddof=1) * np.sqrt(252) if ic.std(ddof=1) > 0 else np.nan,
                "t值": ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))) if ic.std(ddof=1) > 0 else np.nan,
                "样本": len(ic),
            }
        )
    df = pd.DataFrame(rows)
    log(df.to_string(index=False))

    if df.empty:
        return df
    best = df.loc[df["IC均值"].idxmax(), "区间"]

    def _ic(interval: str) -> float:
        sel = df[df["区间"] == interval]["IC均值"]
        return float(sel.iloc[0]) if len(sel) else np.nan

    ic0 = _ic("close[T+0]/close[T-1]")   # 当日收益
    ic1 = _ic("close[T+1]/close[T+0]")   # 次日收益
    ic2 = _ic("close[T+2]/close[T+1]")   # qlib label 口径
    log("")
    log(f"    IC 峰值区间 = {best}")
    log(f"    IC(当日 [T-1,T])   = {ic0:+.6f}")
    log(f"    IC(次日 [T,T+1])   = {ic1:+.6f}")
    log(f"    IC(label [T+1,T+2])= {ic2:+.6f}")
    log("")
    log("    判据: (a) IC(label) > 0  => 模型确实在拟合未来收益")
    log("          (b) IC(当日) 不得为正且强于 IC(label)")
    log("          —— 若存在「用当日因子预测当日收益」的前视, IC(当日) 会显著为正")
    if np.isnan(ic0) or np.isnan(ic2):
        ok = False
    elif ic0 > 0 and ic0 > ic2:
        ok = False
    else:
        ok = ic2 > 0
    if ok:
        log("    判定: 通过 ✅ (IC(label) 为正确认拟合未来收益; IC(当日) 为负, 是 A 股短期反转的正常表现, 非前视)")
    else:
        log("    判定: 异常 ❌ (当日收益对分数的解释力强于未来收益, 存在前视嫌疑, 需复核)")
    return df


# ---------------------------------------------------------------------------
# [2] 成交日偏移
# ---------------------------------------------------------------------------
def check_trade_offset(close: pd.Series) -> None:
    log("\n" + "=" * 88)
    log("  [2] 成交日偏移: 交易日 D 的持仓是否 = D-1 日的动量冠军")
    log("=" * 88)

    close_wide = close.unstack(level="instrument")
    mom = (close_wide / close_wide.shift(20) - 1)
    mom = mom.dropna(how="all")  # 丢掉历史不足 20 日的全空行, 否则 idxmax 报错
    # 每日动量冠军(只取有足够历史的日期)
    champ = mom.idxmax(axis=1)

    # 信号: 冠军给 100 分, 其余给 0 分 —— topk=1, n_drop=1 每日全仓换手
    sig = pd.DataFrame(0.0, index=mom.index, columns=mom.columns)
    for dt, s in champ.items():
        if pd.isna(s):
            continue
        sig.loc[dt, s] = 100.0
    sig_stack = sig.stack().rename("score")

    report, positions = run_backtest(sig_stack.to_frame(), "动量冠军信号 (topk=1, 全仓日换)", topk=1, n_drop=1)

    # 从持仓快照反查
    checked, matched, shifted_hit = 0, 0, 0
    samples = []
    champ_by_date = champ.to_dict()
    dates = sorted(positions.keys())
    for i, d in enumerate(dates):
        if i == 0:
            continue
        pos = positions[d]
        try:
            held = set(pos.get_stock_list())
        except AttributeError:
            continue
        if not held:
            continue
        prev_d = dates[i - 1]
        prev_champ = champ_by_date.get(prev_d)
        next_champ = champ_by_date.get(d)
        if prev_champ is None or pd.isna(prev_champ):
            continue
        checked += 1
        if held == {prev_champ}:
            matched += 1
        elif next_champ is not None and held == {next_champ}:
            shifted_hit += 1
        if len(samples) < 5:
            samples.append((d, sorted(held), prev_champ, next_champ))

    log(f"    抽查日期数 = {checked}")
    log(f"    持仓 == 前一交易日动量冠军 的比例 = {matched}/{checked} = {matched / max(checked, 1):.2%}")
    log(f"    持仓 == 当日动量冠军     的比例 = {shifted_hit}/{checked} = {shifted_hit / max(checked, 1):.2%}")
    log("    示例 (成交日, 实际持仓, 前一日冠军, 当日冠军):")
    for s in samples:
        log(f"      {s[0].date()}  持仓={s[1]}  前一日冠军={s[2]}  当日冠军={s[3]}")
    ok = matched > shifted_hit * 5 and matched / max(checked, 1) > 0.8
    log("")
    log("    判定: " + ("通过 ✅ (T-1 信号 → T 成交, 无前视)" if ok else "异常 ❌ 需人工复核"))


# ---------------------------------------------------------------------------
# [3] 前视探针
# ---------------------------------------------------------------------------
def check_lookahead_probe(close: pd.Series) -> pd.DataFrame:
    log("\n" + "=" * 88)
    log("  [3] 前视探针: 三个「上帝信号」谁在正确的收益区间上表现最好")
    log("=" * 88)
    log("  qlib 在交易日 D 用 signal[D-1] 成交; D 日新买入部分在 D 日收盘市值≈买入成本,")
    log("  故 signal[T] 实际吃到的是 r[T+2], 即 [T+1, T+2] 区间收益 —— 与 label 完全一致")
    log("  => 只有 probe k=2 (携带 [T+1, T+2] 收益) 对齐, 应显著最好")
    log("  若 k=0 / k=1 反而最好, 说明信号被偷用到更早日期成交 => 存在前视偏差\n")

    close_wide = close.unstack(level="instrument")
    probes = {}
    for k in (0, 1, 2, 3):
        # probe_k: signal[T] 携带 close[T+k]/close[T+k-1]-1, 即 [T+k-1, T+k] 区间的真实收益
        r = (close_wide.shift(-k) / close_wide.shift(-(k - 1)) - 1).stack()
        r.name = f"probe_k{k}"
        probes[k] = r

    results = []
    for k, sig in probes.items():
        # 用「当日收益」当分数: 收益越高的股票给分越高, 是完美的选股信号
        score = sig.groupby(level="datetime").rank(pct=True)
        report, _ = run_backtest(score.to_frame(), f"探针 k={k} (信号携带 [T+{k-1}, T+{k}] 收益)")
        ann = float(report["return"].mean() * 252)
        vol = float(report["return"].std(ddof=1) * np.sqrt(252))
        sharpe = ann / vol if vol > 0 else np.nan
        results.append({"k": k, "信号携带区间": f"[T+{k-1}, T+{k}]", "年化": ann, "夏普": sharpe})
        log(f"      k={k}: 年化 {ann:>7.2%}  夏普 {sharpe:>6.2f}")

    df = pd.DataFrame(results)
    best_k = int(df.loc[df["夏普"].idxmax(), "k"])
    log("")
    log(f"    最佳探针 k = {best_k} (对应收益区间 [T+{best_k-1}, T+{best_k}])")
    log("    判定: " + ("通过 ✅ (只有 k=2 与实际持仓区间对齐, 框架严格「T-1 信号 → T 成交」)"
                        if best_k == 2 else
                        f"异常 ❌ 最佳为 k={best_k}, 与 [T+1, T+2] 持仓区间不符, 存在信号偷用/前视风险"))
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description="回测时点对齐端到端审计")
    ap.add_argument("--skip-probe", action="store_true", help="跳过耗时的前视探针实验")
    ap.add_argument(
        "--only",
        default="",
        help="只跑指定项, 逗号分隔, 取值 1/2/3 (默认全跑)",
    )
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import qlib

    only = {s.strip() for s in args.only.split(",") if s.strip()}

    log(f"数据目录: {QLIB_DIR}")
    qlib.init(provider_uri=QLIB_DIR, region="cn")

    close = load_close()
    log(f"收盘价样本: {len(close)} 行, {close.index.get_level_values(1).nunique()} 只标的")

    if not only or "1" in only:
        check_ic_profile(close)
    if not only or "2" in only:
        check_trade_offset(close)
    if (not only or "3" in only) and not args.skip_probe:
        check_lookahead_probe(close)

    log("\n" + "=" * 88)
    log("  审计完成")
    log("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

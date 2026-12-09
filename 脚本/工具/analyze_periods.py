#!/usr/bin/env python3
"""从 mlruns 回测 artifact 提取「分段表现」与「策略有效性指标」.

每个实验目录保存了完整回测产出:
    portfolio_analysis/report_normal_1day.pkl    日频组合账本(收益/换手/成本/基准)
    portfolio_analysis/indicators_normal_1day.pkl 每日指标(持仓数/成交额)
    portfolio_analysis/positions_normal_1day.pkl  每日持仓明细(算集中度)
    sig_analysis/ic.pkl / ric.pkl                IC 与 Rank IC 时间序列

用法:
    python 脚本/工具/analyze_periods.py
    python 脚本/工具/analyze_periods.py --freq quarter
"""

from pathlib import Path
import sys
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
MLRUNS = os.path.join(PROJECT, "mlruns")
REPORTS = os.path.join(PROJECT, "reports")

TRADING_DAYS = 252

EXPERIMENTS = {
    "bench_lightgbm_a158": "LightGBM+Alpha158",
    "bench_doubleensemble_a158": "DoubleEnsemble+Alpha158",
    "bench_xgboost_a158": "XGBoost+Alpha158",
    "bench_catboost_a158": "CatBoost+Alpha158",
    "bench_linear_a158": "Linear+Alpha158",
    "bench_mlp_a158": "MLP+Alpha158",
    "bench_tra_a158": "TRA+Alpha158",
    "bench_transformer_a158": "Transformer+Alpha158",
    "bench_tcn_a158": "TCN+Alpha158",
    "bench_localformer_a158": "Localformer+Alpha158",
    "bench_alstm_a158": "ALSTM+Alpha158",
    "bench_gats_a158": "GATs+Alpha158",
    "bench_lstm_a158": "LSTM+Alpha158",
    "bench_gru_a158": "GRU+Alpha158",
    "bench_tabnet_a158": "TabNet+Alpha158",
    "bench_lightgbm_a360": "LightGBM+Alpha360",
    "bench_doubleensemble_a360": "DoubleEnsemble+Alpha360",
    "bench_xgboost_a360": "XGBoost+Alpha360",
    "bench_catboost_a360": "CatBoost+Alpha360",
    "bench_mlp_a360": "MLP+Alpha360",
}


# ---------------------------------------------------------------- 载入 artifact


def find_run_dirs() -> dict:
    """扫描 mlruns, 返回 {experiment_name: 最新 run 目录}."""
    out = {}
    for exp_dir in sorted(glob.glob(os.path.join(MLRUNS, "*"))):
        meta = os.path.join(exp_dir, "meta.yaml")
        if not os.path.exists(meta):
            continue
        name = ""
        with open(meta) as f:
            for line in f:
                if line.strip().startswith("name:"):
                    name = line.split("name:", 1)[1].strip()
                    break
        if not name.startswith("bench_"):
            continue
        runs = [
            d
            for d in glob.glob(os.path.join(exp_dir, "*"))
            if os.path.isdir(d)
            and os.path.exists(os.path.join(d, "artifacts", "portfolio_analysis"))
        ]
        if not runs:
            continue
        out[name] = max(runs, key=os.path.getmtime)
    return out


def load_run(run_dir: str) -> dict:
    """读入一个 run 的全部可用 artifact."""
    art = os.path.join(run_dir, "artifacts")
    res = {}

    # report 文件名随 trade_unit 变化(1day/5day/...), 用 glob 兼容
    reports = sorted(glob.glob(os.path.join(art, "portfolio_analysis", "report_normal_*.pkl")))
    if reports:
        df = pd.read_pickle(reports[0])
        df.index = pd.to_datetime(df.index)
        res["report"] = df
        # qlib 的 report 里 return 列是**不含手续费**的毛收益(见 report.py 文档),
        # 手续费记在 cost/total_cost 列; account 列才是**已扣成本**的真实净值.
        # 主口径用 net(真实可实现), 毛口径作为对照一并输出.
        acct = df["account"].astype(float)
        res["net"] = acct.pct_change().fillna(0.0)
        res["gross"] = df["return"].astype(float)
        m = re.search(r"report_normal_(\d+)(day|week|month)", os.path.basename(reports[0]))
        if m:
            res["freq"] = (int(m.group(1)), m.group(2))
        else:
            res["freq"] = (1, "day")

    p = os.path.join(art, "portfolio_analysis", "indicators_normal_1day.pkl")
    if os.path.exists(p):
        res["indicators"] = pd.read_pickle(p)

    p = os.path.join(art, "portfolio_analysis", "positions_normal_1day.pkl")
    if os.path.exists(p):
        res["positions"] = pd.read_pickle(p)

    for key, fname in (("ic", "ic.pkl"), ("ric", "ric.pkl")):
        p = os.path.join(art, "sig_analysis", fname)
        if os.path.exists(p):
            res[key] = pd.read_pickle(p)

    return res


# ---------------------------------------------------------------- 指标计算


PER_YEAR = {"day": 252, "week": 52, "month": 12}


def period_stats(r: pd.Series, bench: pd.Series | None = None, freq=1) -> dict:
    """一段连续区间的风险收益指标(复利口径).

    freq 可以是整数(每期交易日数) 或 (count, base) 元组, base 取 day/week/month.
    年化按每年期数折算: day -> 252/count, week -> 52, month -> 12.
    """
    r = r.dropna()
    if len(r) < 2:
        return {}
    n = len(r)
    if isinstance(freq, tuple):
        count, base = freq
        per_year = PER_YEAR.get(base, 252) / max(count, 1)
    else:
        per_year = TRADING_DAYS / max(int(freq), 1)
    cum = (1.0 + r).cumprod()
    total = cum.iloc[-1] - 1.0
    years = n / per_year
    ann = (1.0 + total) ** (1.0 / years) - 1.0 if years > 0 else float("nan")
    vol = r.std(ddof=1) * np.sqrt(per_year)
    sharpe = (r.mean() * per_year) / vol if vol > 0 else float("nan")
    neg = r[r < 0]
    downside = neg.std(ddof=1) * np.sqrt(per_year) if len(neg) > 1 else float("nan")
    sortino = (r.mean() * per_year) / downside if downside and downside > 0 else float("nan")
    dd = cum / cum.cummax() - 1.0
    mdd = dd.min()
    calmar = ann / abs(mdd) if mdd < 0 else float("nan")
    under = dd < -1e-12
    longest, cur = 0, 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    wins, losses = r[r > 0], r[r < 0]
    payoff = (
        abs(wins.mean() / losses.mean())
        if len(wins) and len(losses) and losses.mean() != 0
        else float("nan")
    )
    out = {
        "交易日": n,
        "区间收益": total,
        "年化收益": ann,
        "年化波动": vol,
        "夏普": sharpe,
        "索提诺": sortino,
        "最大回撤": mdd,
        "卡玛": calmar,
        "最长回撤天数": longest,
        "日胜率": len(wins) / n,
        "盈亏比": payoff,
        "偏度": r.skew(),
        "峰度": r.kurtosis(),
    }
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        if len(b) > 1:
            btotal = (1.0 + b).cumprod().iloc[-1] - 1.0
            bann = (1.0 + btotal) ** (1.0 / (len(b) / per_year)) - 1.0
            ex = (r.reindex(b.index) - b).dropna()
            te = ex.std(ddof=1) * np.sqrt(per_year)
            out["基准收益"] = btotal
            out["基准年化"] = bann
            out["超额年化"] = ann - bann
            out["跟踪误差"] = te
            out["信息比率"] = (ex.mean() * per_year) / te if te > 0 else float("nan")
    return out


def signal_metrics(ic: pd.Series) -> dict:
    """IC 序列指标: 强度/稳定性/自相关."""
    if ic is None or len(ic.dropna()) < 3:
        return {}
    s = ic.dropna()
    mean, std = s.mean(), s.std(ddof=1)
    return {
        "IC均值": mean,
        "IC标准差": std,
        "ICIR": mean / std if std > 0 else float("nan"),
        "IC胜率": (s > 0).mean(),
        "IC绝对值均值": s.abs().mean(),
        "IC自相关": s.autocorr(1) if len(s) > 3 else float("nan"),
        "IC天数": len(s),
    }


def _nw_t(x: np.ndarray, lag: int = 5) -> float:
    """Newey-West 修正的 t 统计量.

    lrv = gamma_0 + 2 * sum_{l=1}^{L} w_l * gamma_l,  w_l = 1 - l/(L+1)
    注意: 必须用 numpy 数组做滞后乘积. 若用 pandas Series, r[l:] 与 r[:-l]
    会按 index 对齐到同一行, 相乘退化成自身平方, lrv 被严重高估.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < lag + 5:
        return float("nan")
    mu = x.mean()
    lrv = float(((x - mu) ** 2).mean())
    for l in range(1, lag + 1):
        gl = float(((x[l:] - mu) * (x[:-l] - mu)).mean())
        lrv += 2.0 * (1.0 - l / (lag + 1.0)) * gl
    if lrv <= 0:
        return float("nan")
    return float(mu / np.sqrt(lrv / n))


def _plain_t(x: np.ndarray) -> float:
    """普通 t 统计量(假设样本独立)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    sd = x.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float(x.mean() / (sd / np.sqrt(n)))


def stat_tests(r: pd.Series, bench: pd.Series | None = None) -> dict:
    """均值显著性检验.

    两套指标各司其职:
      - 策略总收益的 t 值: 只说明"策略赚了钱", 可能只是 beta 贡献
      - 超额收益的 t 值: 才说明"alpha 显著为正", 这是判断策略有效性的关键
    两者都用 Newey-West 修正, 因为日收益存在正自相关, 普通 t 检验会高估显著性.
    """
    r = r.dropna()
    if len(r) < 10:
        return {}
    out = {
        "均值t值": _plain_t(r.to_numpy()),
        "NW-t值": _nw_t(r.to_numpy()),
    }
    if bench is not None:
        b = bench.reindex(r.index)
        ex = (r - b).dropna()
        if len(ex) >= 10:
            out["超额均值t值"] = _plain_t(ex.to_numpy())
            out["超额NW-t值"] = _nw_t(ex.to_numpy())
            out["超额日胜率"] = float((ex > 0).mean())
    return out


def concentration(positions: dict) -> dict:
    """持仓集中度: 有效持仓数(1/HHI) 与 Top5 权重.

    positions 的值是 qlib 的 Position 对象, 需通过 .position 取内部 dict,
    其中 'cash' / 'now_account_value' 是保留键, 其余键为股票代码.
    """
    if not positions:
        return {}
    eff, top5 = [], []
    for _dt, rec in positions.items():
        pos = getattr(rec, "position", None)
        if not isinstance(pos, dict):
            continue
        stocks = {k: v for k, v in pos.items() if k not in ("cash", "now_account_value")}
        if not stocks:
            continue
        vals = []
        for _code, info in stocks.items():
            w = info.get("weight") if isinstance(info, dict) else None
            if w is None and isinstance(info, dict):
                w = info.get("value", 0.0)
            if w is not None:
                vals.append(abs(float(w)))
        if not vals:
            continue
        tot = sum(vals)
        if tot <= 0:
            continue
        w = np.array(vals) / tot
        hhi = float((w**2).sum())
        eff.append(1.0 / hhi if hhi > 0 else float("nan"))
        top5.append(float(np.sort(w)[::-1][:5].sum()))
    if not eff:
        return {}
    return {
        "有效持仓数": float(np.mean(eff)),
        "Top5权重": float(np.mean(top5)),
    }


def robustness(r: pd.Series, bench: pd.Series | None = None) -> dict:
    """滚动窗口稳健性: 策略是否"靠某一段行情吃饭"."""
    r = r.dropna()
    if len(r) < 60:
        return {}
    out = {}
    # 252 日滚动夏普
    roll = r.rolling(252).apply(lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252), raw=True)
    roll = roll.dropna()
    if len(roll):
        out["滚动夏普均值"] = float(roll.mean())
        out["滚动夏普最低"] = float(roll.min())
        out["滚动夏普为正比例"] = float((roll > 0).mean())
    # 月度胜率
    try:
        monthly = r.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    except (ValueError, TypeError):
        monthly = r.resample("M").apply(lambda x: (1.0 + x).prod() - 1.0)
    monthly = monthly.dropna()
    if len(monthly):
        out["月度胜率"] = float((monthly > 0).mean())
        out["最好月份"] = float(monthly.max())
        out["最差月份"] = float(monthly.min())
        if bench is not None:
            bm = bench.reindex(r.index).resample(monthly.index.freq if hasattr(monthly.index, "freq") else "ME")
            bm = bm.apply(lambda x: (1.0 + x).prod() - 1.0).dropna()
            common = monthly.index.intersection(bm.index)
            if len(common):
                ex = monthly.loc[common] - bm.loc[common]
                out["超额月度胜率"] = float((ex > 0).mean())
    # 日收益自相关: 正自相关会削弱普通 t 检验的可信度
    out["收益自相关"] = float(r.autocorr(1))
    out["超额日胜率"] = float((r > 0).mean())
    return out


# ---------------------------------------------------------------- 分段切分


def split_periods(r: pd.Series, bench: pd.Series | None, span: str, freq: int = 1) -> list:
    """按年/季切分, 返回 [{区间标签, 指标...}]."""
    r = r.dropna()
    out = []
    if span == "year":
        groups = [(str(y), r.index.year == y) for y in sorted(set(r.index.year))]
    else:
        q = r.index.year * 10 + r.index.quarter
        groups = [
            (f"{int(v) // 10}Q{int(v) % 10}", q == v) for v in sorted(set(q))
        ]
    for label, mask in groups:
        sub = r[mask]
        if len(sub) < 5:
            continue
        b = bench[mask] if bench is not None else None
        st = period_stats(sub, b, freq)
        if st:
            st["区间"] = label
            out.append(st)
    return out






# ---------------------------------------------------------------- 报告输出


def fmt_pct(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:.2%}"


def fmt_num(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:.{d}f}"


def print_period_table(all_periods: dict, freq: str) -> None:
    """所有模型 x 所有区间的横向对比."""
    if not all_periods:
        return
    labels = []
    for _name, rows in all_periods.items():
        for r in rows:
            if r["区间"] not in labels:
                labels.append(r["区间"])
    labels = sorted(labels)

    title = "分年度" if freq == "year" else "分季度"
    print("\n" + "=" * 100)
    print(f"  {title}表现对比 (复利口径, 已扣交易成本)")
    print("=" * 100)
    print(f"{'模型':<24}" + "".join(f"{lb:>10}" for lb in labels))
    print("-" * 100)
    order = sorted(
        all_periods.items(),
        key=lambda kv: -sum(r.get("年化收益", 0) for r in kv[1]) / max(len(kv[1]), 1),
    )
    for name, rows in order:
        m = {r["区间"]: r for r in rows}
        line = f"{name:<24}"
        for lb in labels:
            line += f"{fmt_pct(m.get(lb, {}).get('区间收益')):>10}"
        print(line)
    print("-" * 100)
    line = f"{'沪深300基准':<24}"
    for lb in labels:
        v = None
        for _n, rows in all_periods.items():
            for r in rows:
                if r["区间"] == lb and "基准收益" in r:
                    v = r["基准收益"]
                    break
            if v is not None:
                break
        line += f"{fmt_pct(v):>10}"
    print(line)
    print("=" * 100)


def print_validity_table(all_valid: dict) -> None:
    """有效性指标汇总表."""
    if not all_valid:
        return
    # (表头, 指标 key, 格式化函数)
    cols = [
        ("年化收益", "年化收益", fmt_pct),
        ("毛年化收益", "毛年化收益", fmt_pct),
        ("年化波动", "年化波动", fmt_pct),
        ("夏普", "夏普", fmt_num),
        ("索提诺", "索提诺", fmt_num),
        ("最大回撤", "最大回撤", fmt_pct),
        ("卡玛", "卡玛", fmt_num),
        ("信息比率", "信息比率", fmt_num),
        ("日胜率", "日胜率", fmt_pct),
        ("盈亏比", "盈亏比", fmt_num),
        ("换手倍/年", "年化换手", fmt_num),
        ("成本/本金", "成本占比", fmt_pct),
        ("成本/毛利", "成本/毛利", fmt_pct),
        ("IC均值", "IC均值", lambda x: fmt_num(x, 4)),
        ("ICIR", "ICIR", fmt_num),
        ("IC胜率", "IC胜率", fmt_pct),
        ("有效持仓数", "有效持仓数", fmt_num),
        ("Top5权重", "Top5权重", fmt_pct),
        ("均值t值", "均值t值", fmt_num),
        ("NW-t值", "NW-t值", fmt_num),
        ("超额t值", "超额均值t值", fmt_num),
        ("超额NW-t", "超额NW-t值", fmt_num),
    ]
    print("\n" + "=" * 160)
    print("  策略有效性指标汇总")
    print("=" * 148)
    print(f"{'模型':<24}" + "".join(f"{c[0]:>12}" for c in cols))
    print("-" * 160)
    for name, v in all_valid.items():
        line = f"{name:<24}"
        for _hdr, key, f in cols:
            line += f"{f(v.get(key)):>12}"
        print(line)
    print("=" * 148)


def print_consistency(all_periods: dict) -> None:
    """稳健性: 各模型在多少个年度跑赢基准/取得正收益."""
    if not all_periods:
        return
    print("\n" + "=" * 100)
    print("  跨年度一致性(稳健性)检查")
    print("=" * 100)
    print(f"{'模型':<24}{'盈利年数':>10}{'跑赢基准年数':>14}{'最差年度':>12}{'最好年度':>12}{'年度收益离散':>14}")
    print("-" * 100)
    for name, rows in all_periods.items():
        rets = [r.get("区间收益", np.nan) for r in rows]
        exs = [
            r.get("区间收益", np.nan) - r.get("基准收益", np.nan)
            for r in rows
            if "基准收益" in r
        ]
        win_years = sum(1 for x in rets if x == x and x > 0)
        beat = sum(1 for x in exs if x == x and x > 0)
        worst = min(rets) if rets else np.nan
        best = max(rets) if rets else np.nan
        std = float(np.nanstd(rets)) if rets else np.nan
        print(
            f"{name:<24}{f'{win_years}/{len(rets)}':>10}{f'{beat}/{len(exs)}':>14}"
            f"{fmt_pct(worst):>12}{fmt_pct(best):>12}{fmt_pct(std):>14}"
        )
    print("=" * 100)


# ---------------------------------------------------------------- 主流程


def print_robustness_table(all_valid: dict) -> None:
    """滚动窗口稳健性汇总."""
    if not all_valid:
        return
    cols = [
        ("滚动夏普均值", "滚动夏普均值", fmt_num),
        ("滚动夏普最低", "滚动夏普最低", fmt_num),
        ("夏普>0比例", "滚动夏普为正比例", fmt_pct),
        ("月度胜率", "月度胜率", fmt_pct),
        ("超额月胜率", "超额月度胜率", fmt_pct),
        ("最好月份", "最好月份", fmt_pct),
        ("最差月份", "最差月份", fmt_pct),
        ("收益自相关", "收益自相关", fmt_num),
    ]
    print("\n" + "=" * 108)
    print("  滚动窗口稳健性 (252 日滚动夏普 / 月度胜率)")
    print("=" * 108)
    print(f"{'模型':<24}" + "".join(f"{c[0]:>12}" for c in cols))
    print("-" * 108)
    for name, v in all_valid.items():
        line = f"{name:<24}"
        for _hdr, key, f in cols:
            line += f"{f(v.get(key)):>12}"
        print(line)
    print("=" * 108)


def main() -> int:
    ap = argparse.ArgumentParser(description="回测分段表现与策略有效性指标分析")
    ap.add_argument("--freq", choices=("year", "quarter"), default="year")
    ap.add_argument("--only", default="", help="只分析指定实验, 逗号分隔")
    ap.add_argument("--no-table", action="store_true", help="只写 CSV 不打表")
    args = ap.parse_args()

    os.makedirs(REPORTS, exist_ok=True)
    run_dirs = find_run_dirs()
    if not run_dirs:
        print("mlruns 下没有找到 bench_* 实验")
        return 1

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    all_periods, all_valid = {}, {}

    for exp, run_dir in sorted(run_dirs.items()):
        if only and exp not in only:
            continue
        label = EXPERIMENTS.get(exp)
        if label is None:
            base = exp.replace("bench_", "")
            mf = re.search(r"_freq(.+)$", base)
            if mf:
                core = base[: mf.start()]
                tag = mf.group(1)
                alias = {"1d": "日频", "2d": "2日频", "5d": "周频(5日)", "10d": "10日频",
                         "20d": "月频(20日)", "week": "周频", "month": "月频"}
                label = (
                    f"{EXPERIMENTS.get('bench_' + core, core)} "
                    f"{alias.get(tag, tag)}"
                )
            else:
                label = base
        data = load_run(run_dir)
        rep = data.get("report")
        if rep is None or len(rep) < 30:
            continue
        # 主口径: net = account.pct_change() (已扣手续费, 真实可实现净值)
        r = data.get("net")
        gross = data.get("gross")
        if r is None:
            continue
        bench = rep["bench"].astype(float) if "bench" in rep else None
        freq = data.get("freq", (1, "day"))
        ic = data.get("ic")
        ric = data.get("ric")

        # ---- 分段表现 ----
        periods = split_periods(r, bench, args.freq, freq)
        if periods:
            all_periods[label] = periods
            rows = [{"模型": label, **p} for p in periods]
            tag = "period" if args.freq == "year" else "quarterly"
            pd.DataFrame(rows).to_csv(
                os.path.join(REPORTS, f"{tag}_{label}.csv"), index=False
            )

        # ---- 全期有效性指标 ----
        v = period_stats(r, bench, freq)
        # 毛口径对照(未扣手续费), 用于看成本拖累幅度
        if gross is not None:
            g = period_stats(gross, bench, freq)
            v["毛年化收益"] = g.get("年化收益", float("nan"))
            v["毛夏普"] = g.get("夏普", float("nan"))
            v["毛超额年化"] = g.get("超额年化", float("nan"))
            v["成本拖累年化"] = g.get("年化收益", float("nan")) - v.get("年化收益", float("nan"))
        v.update(signal_metrics(ic))
        sm_ric = signal_metrics(ric)
        v["RankIC均值"] = sm_ric.get("IC均值", float("nan"))
        v["RankICIR"] = sm_ric.get("ICIR", float("nan"))
        v.update(stat_tests(r, bench))
        v.update(robustness(r, bench))
        v.update(concentration(data.get("positions")))
        if "turnover" in rep:
            if isinstance(freq, tuple):
                _count, _base = freq
                per_year = PER_YEAR.get(_base, 252) / max(_count, 1)
            else:
                per_year = TRADING_DAYS / max(int(freq), 1)
            v["年化换手"] = rep["turnover"].astype(float).mean() * per_year
        if "total_cost" in rep and len(rep):
            # total_cost 是逐日累计值, 取末值才是总成本(不可 sum)
            init = rep["account"].iloc[0]
            total_cost = rep["total_cost"].astype(float).iloc[-1]
            v["成本占比"] = total_cost / init if init else float("nan")
            final_acct = rep["account"].astype(float).iloc[-1]
            net_profit = final_acct - init
            # 成本/毛利: 毛利 = 净利 + 成本
            v["净利"] = net_profit / init if init else float("nan")
            v["成本/毛利"] = total_cost / (net_profit + total_cost) if (net_profit + total_cost) > 0 else float("nan")
        all_valid[label] = v
        pd.DataFrame([{"模型": label, **v}]).to_csv(
            os.path.join(REPORTS, f"validity_{label}.csv"), index=False
        )

    if not all_valid:
        print("没有可分析的结果")
        return 1

    if not args.no_table:
        print_period_table(all_periods, args.freq)
        print_validity_table(all_valid)
        print_robustness_table(all_valid)
        print_consistency(all_periods)
        print(
            "\n说明: 收益/波动/回撤为复利口径(与 qlib risk_analysis 的 sum 口径不同);"
            "\n      ICIR = IC均值 / IC标准差; 信息比率 = 超额收益 / 跟踪误差;"
            "\n      年化换手 = 日均换手 x 252; 成本占比 = 累计交易成本 / 初始资金;"
            "\n      有效持仓数 = 1/HHI(越大越分散); NW-t值 = Newey-West(5阶)修正的均值 t 统计;"
            "\n      '均值t值/NW-t值'针对策略总收益, '超额t值/超额NW-t'针对超额收益(相对基准),"
            "\n      后者才是判断 alpha 是否显著为正的关键指标; |t| < 2 表示在 5% 水平上不显著。"
        )

    with open(os.path.join(REPORTS, "validity_all.json"), "w") as f:
        json.dump(all_valid, f, indent=2, ensure_ascii=False, default=float)
    print(f"\n报告已写入 {REPORTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

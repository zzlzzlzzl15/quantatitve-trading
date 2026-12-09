#!/usr/bin/env python3
"""从 mlruns/ 提取所有回测的每日净值, 供绘图与 qlib.vis 使用.

qlib 的回测产物结构:
    mlruns/<exp_id>/<run_id>/artifacts/portfolio_analysis/report_normal_<freq>.pkl
    mlruns/<exp_id>/<run_id>/artifacts/sig_analysis/ic.pkl
experiment 名形如 bench_lightgbm_a158_freq10d, 里面编码了模型与调仓频率.

输出:
    reports/curves.csv          长表: label, date, nav(净), nav_gross(毛), bench, drawdown
    reports/curve_meta.json     每个 label 的元信息(年化/夏普/回撤等)

用法:
    python 脚本/工具/extract_curves.py
"""

from pathlib import Path
import sys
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

TR = 252

# experiment 名 -> (显示名, 调仓频率标签)
NAME_MAP = {
    "bench_lightgbm_a158": ("LightGBM+Alpha158", "日频"),
    "bench_lightgbm_a158_freq1d": ("LightGBM+Alpha158", "日频"),
    "bench_lightgbm_a158_freq2d": ("LightGBM+Alpha158", "2日频"),
    "bench_lightgbm_a158_freq5d": ("LightGBM+Alpha158", "周频(5日)"),
    "bench_lightgbm_a158_freq10d": ("LightGBM+Alpha158", "10日频"),
    "bench_lightgbm_a158_freqweek": ("LightGBM+Alpha158", "周频"),
    "bench_lightgbm_a158_freqmonth": ("LightGBM+Alpha158", "月频"),
    "bench_lightgbm_a158_freq20d": ("LightGBM+Alpha158", "月频(20日)"),
    "bench_xgboost_a158": ("XGBoost+Alpha158", "日频"),
    "bench_catboost_a158": ("CatBoost+Alpha158", "日频"),
    "bench_linear_a158": ("Linear+Alpha158", "日频"),
    "bench_doubleensemble_a158": ("DoubleEnsemble+Alpha158", "日频"),
    "bench_lightgbm_a360": ("LightGBM+Alpha360", "日频"),
    "bench_xgboost_a360": ("XGBoost+Alpha360", "日频"),
    "bench_catboost_a360": ("CatBoost+Alpha360", "日频"),
    "bench_doubleensemble_a360": ("DoubleEnsemble+Alpha360", "日频"),
    "bench_mlp_a158": ("MLP+Alpha158", "日频"),
    "bench_tcn_a158": ("TCN+Alpha158", "日频"),
    "bench_transformer_a158": ("Transformer+Alpha158", "日频"),
    "bench_localformer_a158": ("Localformer+Alpha158", "日频"),
}


def freq_from_file(path: str) -> tuple[str, float]:
    """report_normal_10day.pkl -> ('10day', 25.2).

    qlib 对非日频只记录调仓日的 report, 所以年化必须按"每年期数"折算,
    不能用 len(r)/252(那会把 83 个月的调仓记录当成 83 天).
    口径与 脚本/工具/analyze_periods.py 的 period_stats 保持一致.
    """
    m = re.search(r"report_normal_(\d+)(day|week|month)", os.path.basename(path))
    if not m:
        return "1day", 252.0
    count, base = int(m.group(1)), m.group(2)
    if base == "week":
        per_year = 52.0 / max(count, 1)
    elif base == "month":
        per_year = 12.0 / max(count, 1)
    else:
        per_year = 252.0 / max(count, 1)
    return f"{count}{base}", per_year


def read_report(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_pickle(path)
    except Exception:
        return None
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    df = df.sort_index()
    df.index = pd.DatetimeIndex(df.index)
    return df


def latest_run(exp_dir: str) -> str | None:
    """一个 experiment 下可能有重跑留下的旧 run, 取 start_time 最新的那个."""
    best, best_t = None, -1
    for run_dir in glob.glob(os.path.join(exp_dir, "*")):
        mp = os.path.join(run_dir, "meta.yaml")
        if not os.path.exists(mp):
            continue
        t = 0
        for line in open(mp, encoding="utf-8"):
            if line.startswith("start_time:"):
                t = int(line.split(":", 1)[1].strip())
                break
        if t > best_t:
            best, best_t = run_dir, t
    return best


def metrics(r: pd.Series, per_year: float = 252.0) -> dict:
    r = r.dropna()
    nav = (1 + r).cumprod()
    yrs = max(len(r) / per_year, 1e-9)
    dd = (nav / nav.cummax() - 1)
    return {
        "累计收益": float(nav.iloc[-1] - 1),
        "年化收益": float(nav.iloc[-1] ** (1 / yrs) - 1),
        "年化波动": float(r.std(ddof=1) * np.sqrt(per_year)),
        "夏普": float(r.mean() * per_year / (r.std(ddof=1) * np.sqrt(per_year))),
        "最大回撤": float(dd.min()),
        "期数": int(len(r)),
        "每年期数": float(per_year),
    }


def main() -> int:
    rows = []
    meta = {}
    bench_daily = None  # 统一的基准序列(取日频 run, 口径与 qlib report 一致)

    for exp_dir in sorted(glob.glob(os.path.join(MLRUNS, "*"))):
        mp = os.path.join(exp_dir, "meta.yaml")
        if not os.path.exists(mp):
            continue
        exp_name = ""
        for line in open(mp, encoding="utf-8"):
            if line.startswith("name:"):
                exp_name = line.split("name:", 1)[1].strip()
                break
        if exp_name not in NAME_MAP:
            continue
        model, freq = NAME_MAP[exp_name]

        run_dir = latest_run(exp_dir)
        if run_dir is None:
            continue
        for rp in sorted(glob.glob(os.path.join(run_dir, "artifacts", "portfolio_analysis", "report_normal_*.pkl"))):
            df = read_report(rp)
            if df is None or "account" not in df.columns:
                continue
            ftag, per_year = freq_from_file(rp)
            acct = df["account"].astype(float)
            r_net = acct.pct_change().fillna(0.0)
            nav = acct / acct.iloc[0]
            dd = nav / nav.cummax() - 1
            gross = df["return"].astype(float) if "return" in df.columns else r_net
            bench = df["bench"].astype(float) if "bench" in df.columns else pd.Series(np.nan, index=df.index)

            # qlib 的 bench 列按调仓频率对齐: 非日频的 report 里 bench 是"区间累计",
            # 与日频口径不可比. 基准线统一取日频 run.
            if exp_name == "bench_lightgbm_a158_freq1d":
                bench_daily = bench.copy()

            label = model if freq == "日频" else f"{model} {freq}"
            # 同一 label 可能有多个 run(重跑), 保留后写入的
            if label in meta:
                continue

            rows.append(
                pd.DataFrame(
                    {
                        "label": label,
                        "model": model,
                        "freq": freq,
                        "date": df.index,
                        "nav": nav.values,
                        "nav_gross": (1 + gross).cumprod().values,
                        "drawdown": dd.values,
                        "daily_ret": r_net.values,
                        "per_year": per_year,
                        "trade_freq": ftag,
                    }
                )
            )
            m = metrics(r_net, per_year)
            m.update(
                {
                    "model": model,
                    "freq": freq,
                    "start": str(df.index[0].date()),
                    "file": os.path.relpath(rp, PROJECT),
                }
            )
            meta[label] = m

    if not rows:
        print("没有解析到任何回测产物")
        return 1

    allc = pd.concat(rows, ignore_index=True)

    # 统一基准: 日频 run 的 bench 列, 累计 -2.93%(与 attribution.py 的 A 线一致)
    if bench_daily is None:
        raise SystemExit("未找到日频基准序列")
    bench_nav = (1 + bench_daily.fillna(0.0)).cumprod()
    allc["bench_nav"] = allc["date"].map(bench_nav)

    allc.to_csv(os.path.join(REPORTS, "curves.csv"), index=False, encoding="utf-8-sig")

    bm = metrics(bench_daily.fillna(0.0))
    bm.update({"model": "沪深300", "freq": "基准", "start": str(bench_daily.index[0].date()), "file": "-"})
    meta["沪深300(基准)"] = bm

    with open(os.path.join(REPORTS, "curve_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"解析 {len(meta)-1} 条曲线 -> reports/curves.csv\n")
    df = pd.DataFrame(meta).T
    df = df[["model", "freq", "start", "累计收益", "年化收益", "年化波动", "夏普", "最大回撤"]]
    df = df.sort_values("年化收益", ascending=False)
    print(df.to_string(float_format=lambda x: f"{x:>10.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

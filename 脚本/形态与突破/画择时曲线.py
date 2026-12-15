"""画出**大盘择时曲线** —— 给 TSP 用。

> 2026-12-15 ｜ 用户需求: "给我看一下你的ml的大盘的曲线, 我要看一下你的择时"

## 图的内容 (四层, 从上到下)

    ① 沪深300 指数走势 + 周期分类的背景色 (趋势市/震荡市/过渡期)
    ② 择时信号: 均线信号 + ML信号 (OR投票) + 最终仓位
    ③ 组合净值曲线 (静态S29 / S38择时版) + 等权全市场基准
    ④ 回撤曲线

**关键: ①和②要能对上** —— 交易员看择时就是要看
"信号发出时, 大盘在哪"。

## 输出

    reports/sector_annotation/择时曲线.png
    reports/pattern_events/timing_curve_data.parquet
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "脚本" / "形态与突破"))

from 分周期择时 import classify_regime  # noqa: E402
from ML择时 import build_features  # noqa: E402
from ML择时前视修复 import walk_forward_ml_fixed  # noqa: E402
from 多指数ML择时 import INDICES, load_index  # noqa: E402
from 择时缺陷修复 import min_hold, tsc_standardize  # noqa: E402
from quantlab.patterns.execution_timing_check import (  # noqa: E402
    build_valid_mask, equal_weight_benchmark,
)

OUT_PNG = ROOT / "reports/sector_annotation/择时曲线.png"
OUT_PARQUET = ROOT / "reports/pattern_events/timing_curve_data.parquet"

# 中文字体
plt.rcParams["font.sans-serif"] = ["STHeiti Medium", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

REGIME_COLOR = {
    "趋势市": "#2E7D32",     # 绿
    "震荡市": "#F9A825",     # 橙
    "过渡期": "#BDBDBD",     # 灰
}


def z(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(
        df.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def main() -> int:
    import pickle
    from quantlab.patterns.stock_trade_constraints import (
        build_constrained_backtest, limit_flags_wide,
    )

    print("加载数据 ...", flush=True)
    with open(ROOT / "reports/stock_rotation/prepare_cache.pkl", "rb") as f:
        obj = pickle.load(f)
    wide = obj["wide"]
    px = wide["close"].loc[lambda d: d.index >= pd.Timestamp("2016-01-01")]
    fac = {"amt20": wide["amt20"].reindex(index=px.index,
                                          columns=px.columns),
           "hist_n": wide["hist_n"].reindex(index=px.index,
                                            columns=px.columns)}
    valid = build_valid_mask(px, fac)
    bench = equal_weight_benchmark(px, valid)
    lu, ld = limit_flags_wide(wide, px.index)
    dr = px.pct_change()

    print("计算股票腿 ...", flush=True)
    score = 0.75 * z(-dr.rolling(120, min_periods=80).std()) \
        + 0.50 * z(px.shift(21) / px.shift(241) - 1.0)
    r = build_constrained_backtest(px, score, fac, "combined", 20, "M",
                                   0.15, 3.0, True, lu, ld, exec_lag=1)
    leg_static = pd.Series(r["daily_ret"], index=px.index[:len(r["daily_ret"])])

    print("计算择时信号 ...", flush=True)
    idx_all = load_index("000300.SH").reindex(px.index).ffill()
    reg = classify_regime(idx_all)
    rgs = reg["regime"].shift(1).fillna("过渡期")
    ma250 = idx_all.rolling(250, min_periods=125).mean()
    sig_ma = (idx_all > ma250).astype(float).shift(1).fillna(0.0)

    S = {}
    for sym in INDICES:
        s = load_index(sym)
        X = build_features(s)
        y = (s.shift(-10) / s - 1.0) - (s / s.shift(60) - 1.0)
        yy = sorted(set(X.index.year))
        oos = walk_forward_ml_fixed(X, y, yy, train_years=3,
                                   horizon=10).reindex(px.index)
        zt = tsc_standardize(oos)
        sg = (zt < -1.0).astype(float).shift(1).fillna(0.0)
        sg[zt.isna()] = 0.0
        S[sym] = sg
    sig_ml = (pd.DataFrame(S) > 0).any(axis=1).astype(float)

    rc = pd.Series(np.where(rgs == "趋势市", 1.0,
                            np.where(rgs == "震荡市", 2.0, 0.0)), index=px.index)
    rg = min_hold(rc, 20).map({1.0: "趋势市", 2.0: "震荡市", 0.0: "过渡期"})
    it, ir = (rg == "趋势市"), (rg == "震荡市")
    sig_pos = pd.Series(0.0, index=px.index)
    sig_pos[it] = np.maximum(sig_ma[it], sig_ml[it])
    sig_pos[ir] = sig_ma[ir]

    combo = sig_pos * leg_static
    nav_static = (1 + leg_static).cumprod()
    nav_combo = (1 + combo).cumprod()
    nav_bench = (1 + pd.Series(bench, index=px.index)).cumprod()

    # ── 画图 ──
    print("画图 ...", flush=True)
    fig, axes = plt.subplots(4, 1, figsize=(19, 13), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.4, 2.4, 1.4]})
    fig.patch.set_facecolor("#0F1115")

    for ax in axes:
        ax.set_facecolor("#151922")
        ax.grid(True, color="#2A3140", alpha=0.5, linewidth=0.6)
        for s in ax.spines.values():
            s.set_color("#2A3140")
        ax.tick_params(colors="#9AA4B2", labelsize=9)
        ax.yaxis.label.set_color("#9AA4B2")
        ax.xaxis.label.set_color("#9AA4B2")

    # ① 沪深300 + 周期背景
    ax = axes[0]
    # 周期用**底部色带**表示 (不遮大盘线), 图例仍标出
    lo = idx_all.min() * 0.92
    for g, col in REGIME_COLOR.items():
        m = (rg == g).to_numpy()
        if not m.any():
            continue
        ax.fill_between(np.arange(len(idx_all)), lo, idx_all.min() * 0.985,
                        where=m, color=col, alpha=0.85, step="mid",
                        label=f"{g}")
    ax.plot(idx_all.to_numpy(), color="#4FC3F7", linewidth=1.5,
            label="沪深300")
    ax.plot(ma250.to_numpy(), color="#FFB74D", linewidth=1.2, ls="--",
            label="250日均线")
    ax.set_ylim(lo, idx_all.max() * 1.05)
    ax.set_ylabel("沪深300", color="#9AA4B2")
    ax.legend(loc="upper left", fontsize=9, facecolor="#1A1F2A",
              edgecolor="#2A3140", labelcolor="#CFD8DC", ncol=5)
    ax.set_title("①  大盘走势与市场周期分类（背景色）",
                 color="#E8EDF2", fontsize=12, loc="left", pad=8)

    # ② 择时信号 —— 三个子行, 各自独立, 避免叠在一起看不清
    ax = axes[1]
    # 背景: 最终仓位 (0/1) 用色块表示"持有/空仓"
    ax.fill_between(np.arange(len(sig_pos)), sig_pos.to_numpy(),
                    color="#66BB6A", alpha=0.30, step="mid",
                    label="持有")
    # 均线信号与 ML 信号画成**标记点** (只标变化处), 不画连线
    def marks(sig, color, label, y):
        v = sig.to_numpy()
        ch = np.where(np.diff(v, prepend=0) != 0)[0]
        ax.scatter(ch, np.full(len(ch), y), s=16, color=color, zorder=5,
                   label=label, edgecolors="#0F1115", linewidths=0.4)
    marks(sig_ma, "#FFB74D", "均线信号翻转", 0.72)
    marks(sig_ml, "#BA68C8", "ML信号翻转", 0.42)
    # 周期色带 (细条)
    for g, col in REGIME_COLOR.items():
        m = (rg == g).to_numpy()
        if m.any():
            ax.fill_between(np.arange(len(rg)), 0.06, 0.16, where=m,
                            color=col, alpha=0.5, step="mid")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.1, 0.45, 0.75])
    ax.set_yticklabels(["周期", "ML", "均线"], fontsize=8)
    ax.set_ylabel("信号", color="#9AA4B2")
    ax.legend(loc="upper left", fontsize=9, facecolor="#1A1F2A",
              edgecolor="#2A3140", labelcolor="#CFD8DC", ncol=4)
    ax.set_title("②  择时信号（绿块=持有期；下方色带=市场周期）",
                 color="#E8EDF2", fontsize=12, loc="left", pad=8)

    # ③ 净值
    ax = axes[2]
    ax.plot(nav_static.to_numpy(), color="#78909C", linewidth=1.3,
            label="纯股票腿 (不择时)")
    ax.plot(nav_combo.to_numpy(), color="#66BB6A", linewidth=1.8,
            label="S38 定稿 (择时 + 选股)")
    ax.plot(nav_bench.to_numpy(), color="#EF5350", linewidth=1.1, ls="--",
            label="等权全市场基准")
    ax.set_yscale("log")
    ax.set_ylabel("净值 (对数)", color="#9AA4B2")
    ax.legend(loc="upper left", fontsize=9, facecolor="#1A1F2A",
              edgecolor="#2A3140", labelcolor="#CFD8DC", ncol=3)
    ax.set_title("③  净值对比", color="#E8EDF2", fontsize=12, loc="left", pad=8)

    # ④ 回撤
    ax = axes[3]
    dd_s = (nav_static / nav_static.cummax() - 1).to_numpy()
    dd_c = (nav_combo / nav_combo.cummax() - 1).to_numpy()
    ax.fill_between(np.arange(len(dd_c)), dd_c, 0, color="#66BB6A", alpha=0.3)
    ax.plot(dd_c, color="#66BB6A", linewidth=1.2)
    ax.plot(dd_s, color="#78909C", linewidth=1.0, alpha=0.8)
    ax.axhline(-0.10, color="#EF5350", linewidth=1.0, ls=":",
               label="回撤约束 -10%")
    ax.set_ylabel("回撤", color="#9AA4B2")
    ax.legend(loc="lower left", fontsize=9, facecolor="#1A1F2A",
              edgecolor="#2A3140", labelcolor="#CFD8DC")
    ax.set_title("④  回撤", color="#E8EDF2", fontsize=12, loc="left", pad=8)

    # x 轴刻度用年份
    ticks = np.where(px.index.year.to_numpy()[1:] !=
                     px.index.year.to_numpy()[:-1])[0] + 1
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([str(px.index[i].year) for i in ticks],
                             rotation=0, fontsize=9)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=110, facecolor="#0F1115",
                bbox_inches="tight")
    plt.close(fig)

    # ── 存数据 ──
    data = pd.DataFrame({
        "index_close": idx_all,
        "ma250": ma250,
        "regime": rg,
        "sig_ma": sig_ma,
        "sig_ml": sig_ml,
        "position": sig_pos,
        "nav_static": nav_static,
        "nav_combo": nav_combo,
        "nav_bench": nav_bench,
        "dd_static": nav_static / nav_static.cummax() - 1,
        "dd_combo": nav_combo / nav_combo.cummax() - 1,
    }, index=px.index)
    data.to_parquet(OUT_PARQUET)

    print(f"\n已保存 {OUT_PNG}")
    print(f"已保存 {OUT_PARQUET}")
    m = metrics_of(nav_combo)
    print(f"\n组合: 年化{m['cagr']:+.2%} 回撤{m['max_dd']:.2%} 夏普{m['sharpe']:.2f}")
    return 0


def metrics_of(nav: pd.Series) -> dict:
    d = nav.pct_change().dropna()
    years = len(d) / 244
    cagr = float(nav.iloc[-1] ** (1 / years) - 1)
    vol = float(d.std(ddof=1) * np.sqrt(244))
    dd = float((nav / nav.cummax() - 1).min())
    return {"cagr": cagr, "vol": vol, "sharpe": cagr / vol if vol else 0,
            "max_dd": dd}


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""生成回测收益曲线对比图.

数据源:
    reports/curves.csv          —— 从 mlruns 提取的全部回测净值(extract_curves.py 产出)
    reports/attribution.csv     —— 四条基准线的日收益(attribution.py 产出)
    reports/random_baseline_*.csv —— 随机/反转/真实信号对照(run_random_baseline.py 产出)

输出:
    reports/figures/fig1_models_nav.png     9 个模型日频净值曲线
    reports/figures/fig2_freq_nav.png       7 种调仓频率净值曲线
    reports/figures/fig3_attribution.png    收益归因分解(策略 vs 等权池 vs 全市场 vs 指数)
    reports/figures/fig4_random.png         随机信号对照
    reports/figures/fig5_drawdown.png       回撤曲线

用法:
    python 脚本/工具/plot_curves.py
"""

from pathlib import Path
import sys
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
REPORTS = os.path.join(PROJECT, "reports")
FIGS = os.path.join(REPORTS, "figures")

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 140
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

COLOR = {
    "XGBoost+Alpha158": "#c0392b",
    "CatBoost+Alpha158": "#e67e22",
    "LightGBM+Alpha158": "#2c7fb8",
    "DoubleEnsemble+Alpha158": "#27ae60",
    "Linear+Alpha158": "#8e44ad",
    "LightGBM+Alpha360": "#16a085",
    "XGBoost+Alpha360": "#d35400",
    "CatBoost+Alpha360": "#7f8c8d",
    "DoubleEnsemble+Alpha360": "#2980b9",
}
PALETTE = [
    "#2c7fb8", "#c0392b", "#27ae60", "#e67e22", "#8e44ad",
    "#16a085", "#d35400", "#7f8c8d", "#2980b9", "#c39bd3",
]


def style(ax, title, subtitle=""):
    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold",
        pad=26 if subtitle else 12,
        loc="left",
    )
    if subtitle:
        ax.text(
            0, 1.012, subtitle, transform=ax.transAxes, fontsize=9, color="#555", va="bottom"
        )
    ax.set_xlabel("日期", fontsize=10)
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load_curves() -> pd.DataFrame:
    c = pd.read_csv(os.path.join(REPORTS, "curves.csv"), parse_dates=["date"])
    return c


def nav_of(c: pd.DataFrame, label: str) -> pd.Series:
    s = c[c["label"] == label].set_index("date")["nav"].sort_index()
    return s


# ------------------------------------------------------------------ 图1: 9 模型
def fig_models(c: pd.DataFrame) -> None:
    daily = c[c["freq"] == "日频"]
    order = (
        daily.groupby("label")["nav"]
        .last()
        .sort_values(ascending=False)
        .index.tolist()
    )
    bench = c.drop_duplicates("date").set_index("date")["bench_nav"].sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    ax = axes[0]
    for i, lab in enumerate(order):
        s = nav_of(c, lab)
        ax.plot(s.index, s.values, lw=1.7, color=PALETTE[i % len(PALETTE)], label=lab)
    ax.plot(bench.index, bench.values, lw=2.2, color="black", ls="--", label="沪深300(基准)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    style(ax, "① 9 个模型日频净值曲线（对数纵轴）", "净收益口径，已扣手续费 · 股票池 CSI300 当前快照")
    ax.legend(fontsize=8.5, ncol=2, loc="lower right", framealpha=0.94)
    ax.set_ylabel("净值（倍）", fontsize=10)

    ax = axes[1]
    for i, lab in enumerate(order):
        s = nav_of(c, lab)
        d = s / s.cummax() - 1
        ax.plot(d.index, d.values * 100, lw=1.5, color=PALETTE[i % len(PALETTE)], label=lab)
    b = bench / bench.cummax() - 1
    ax.plot(b.index, b.values * 100, lw=2.2, color="black", ls="--", label="沪深300(基准)")
    style(ax, "② 同期回撤曲线", "最大回撤：策略 -24%~-33%，基准 -46%")
    ax.legend(fontsize=8.5, ncol=2, loc="lower left", framealpha=0.92)
    ax.set_ylabel("回撤（%）", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig1_models_nav.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig1_models_nav.png")


# ------------------------------------------------------------------ 图2: 频率
def fig_freq(c: pd.DataFrame) -> None:
    freq_labels = [
        "LightGBM+Alpha158",
        "LightGBM+Alpha158 2日频",
        "LightGBM+Alpha158 周频(5日)",
        "LightGBM+Alpha158 10日频",
        "LightGBM+Alpha158 周频",
        "LightGBM+Alpha158 月频",
        "LightGBM+Alpha158 月频(20日)",
    ]
    pretty = [
        "日频", "2日频", "周频(5日)", "10日频", "周频", "月频", "月频(20日)",
    ]
    bench = c.drop_duplicates("date").set_index("date")["bench_nav"].sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    ax = axes[0]
    for i, (lab, p) in enumerate(zip(freq_labels, pretty)):
        s = nav_of(c, lab)
        ax.plot(s.index, s.values, lw=1.8, color=PALETTE[i], label=f"{p} (末值 {s.iloc[-1]:.2f}x)")
    ax.plot(bench.index, bench.values, lw=2.2, color="black", ls="--", label="沪深300(基准)")
    style(
        ax,
        "③ 同一信号、不同调仓周期的净值曲线",
        "仅改 executor.time_per_step，其余完全相同 · 非日频按调仓日阶梯前向填充",
    )
    ax.legend(fontsize=9, loc="upper left", framealpha=0.92)
    ax.set_ylabel("净值（倍）", fontsize=10)

    # 年化收益 vs 换手
    ax = axes[1]
    xs, ys, labs = [], [], []
    import json

    meta = json.load(open(os.path.join(REPORTS, "validity_all.json"), encoding="utf-8"))
    key_map = {
        "日频": "LightGBM+Alpha158 日频",
        "2日频": "LightGBM+Alpha158 2日频",
        "周频(5日)": "LightGBM+Alpha158 周频(5日)",
        "10日频": "LightGBM+Alpha158 10日频",
        "周频": "LightGBM+Alpha158 周频",
        "月频": "LightGBM+Alpha158 月频",
        "月频(20日)": "LightGBM+Alpha158 月频(20日)",
    }
    for i, p in enumerate(pretty):
        k = key_map[p]
        if k not in meta:
            continue
        v = meta[k]
        xs.append(v["年化换手"])
        ys.append(v["年化收益"])
        labs.append(p)
    ax.scatter(xs, ys, s=150, c=PALETTE[: len(xs)], zorder=3, edgecolors="white", linewidths=1.5)
    for x, y, l in zip(xs, ys, labs):
        ax.annotate(l, (x, y), textcoords="offset points", xytext=(8, -4), fontsize=9)
    ax.set_xscale("log")
    style(
        ax,
        "④ 年化收益 vs 年化换手（信噪比）",
        "越靠左上越好 · 数字取自 reports/validity_all.json",
    )
    ax.set_xlabel("年化换手（倍，对数轴）", fontsize=10)
    ax.set_ylabel("年化收益（净）", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig2_freq_nav.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig2_freq_nav.png")


# ------------------------------------------------------------------ 图3: 归因
def fig_attribution() -> None:
    a = pd.read_csv(os.path.join(REPORTS, "attribution.csv"), index_col=0, parse_dates=True)
    nav = (1 + a).cumprod()

    fig, ax = plt.subplots(figsize=(13, 7))
    style_map = {
        "D 策略(LightGBM)": ("D 策略 LightGBM+Alpha158", "#c0392b", 2.6),
        "C 等权csi300快照": ("C 等权持有当前成分股 300 只", "#2c7fb8", 2.0),
        "B 等权全市场": ("B 等权持有全市场 A 股", "#27ae60", 2.0),
        "A 沪深300指数": ("A 沪深300 指数", "black", 2.0),
    }
    for k, (lab, col, lw) in style_map.items():
        s = nav[k]
        ax.plot(s.index, s.values, lw=lw, color=col, label=lab,
                ls="--" if k == "A 沪深300指数" else "-")

    ax.annotate(
        "策略 - 等权300只\n= 真实选股 alpha",
        xy=(pd.Timestamp("2023-06-15"), nav["D 策略(LightGBM)"].loc["2023-06-15"]),
        xytext=(pd.Timestamp("2022-04-01"), 9.0),
        fontsize=10.5, color="#c0392b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.6),
    )
    ax.annotate(
        "等权300只 - 等权全市场\n= 成分股幸存者偏差",
        xy=(pd.Timestamp("2022-08-15"), nav["C 等权csi300快照"].loc["2022-08-15"]),
        xytext=(pd.Timestamp("2021-02-01"), 6.6),
        fontsize=10.5, color="#2c7fb8", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2c7fb8", lw=1.6),
    )
    style(
        ax,
        "⑤ 收益归因：策略的超额到底来自哪里",
        "总超额 +33.01%/年 = 选股alpha +17.48% + 幸存者偏差 +6.77% + 风格暴露 +8.76%",
    )
    ax.legend(fontsize=10, loc="upper left", framealpha=0.92)
    ax.set_ylabel("净值（倍）", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig3_attribution.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig3_attribution.png")


# ------------------------------------------------------------------ 图4: 随机对照
def fig_random() -> None:
    files = {
        "真实信号 (LightGBM+Alpha158)": "random_baseline_真实信号(LightGBM).csv",
        "随机信号（分数逐日打乱）": "random_baseline_随机信号.csv",
        "反转信号（分数取负）": "random_baseline_反转信号.csv",
    }
    a = pd.read_csv(os.path.join(REPORTS, "attribution.csv"), index_col=0, parse_dates=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    ax = axes[0]
    for i, (lab, fn) in enumerate(files.items()):
        df = pd.read_csv(os.path.join(REPORTS, fn), index_col=0, parse_dates=True)
        nav = df["account"].astype(float) / df["account"].astype(float).iloc[0]
        ax.plot(nav.index, nav.values, lw=2.0, color=PALETTE[i], label=lab)
    nav_c = (1 + a["C 等权csi300快照"]).cumprod()
    ax.plot(nav_c.index, nav_c.values, lw=2.0, color="#8e44ad", label="等权持有 300 只（不选股）")
    nav_a = (1 + a["A 沪深300指数"]).cumprod()
    ax.plot(nav_a.index, nav_a.values, lw=2.0, color="black", ls="--", label="沪深300(基准)")
    style(
        ax,
        "⑥ 随机信号对照：模型到底贡献了多少？",
        "股票池/成本/调仓规则完全相同，唯一变量是打分信号",
    )
    ax.legend(fontsize=9, loc="upper left", framealpha=0.92)
    ax.set_ylabel("净值（倍）", fontsize=10)

    ax = axes[1]
    rb = pd.read_csv(os.path.join(REPORTS, "random_baseline.csv"), index_col=0)
    names = list(rb.index)
    vals = rb["年化收益"].values * 100
    cols = ["#c0392b", "#7f8c8d", "#8e44ad", "#2c7fb8"]
    bars = ax.bar(range(len(names)), vals, color=cols[: len(names)], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + (0.8 if v >= 0 else -2.4),
            f"{v:+.1f}%", ha="center", fontsize=10, fontweight="bold",
        )
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("(", "\n(").replace(")", ")\n") for n in names], fontsize=9)
    ax.axhline(0, color="black", lw=1)
    style(ax, "⑦ 四组方案的年化收益对比", "随机信号也能赚 11.67%/年 → 池子自带正 beta")
    ax.set_ylabel("年化收益（净，%）", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig4_random.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig4_random.png")


# ------------------------------------------------------------------ 图5: 回撤
def fig_drawdown(c: pd.DataFrame) -> None:
    daily = c[c["freq"] == "日频"]
    order = (
        daily.groupby("label")["nav"].last().sort_values(ascending=False).index.tolist()
    )
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i, lab in enumerate(order):
        s = nav_of(c, lab)
        d = s / s.cummax() - 1
        ax.plot(d.index, d.values * 100, lw=1.3, color=COLOR.get(lab, PALETTE[i % len(PALETTE)]), label=lab)
    b = c.drop_duplicates("date").set_index("date")["bench_nav"].sort_index()
    db = b / b.cummax() - 1
    ax.plot(db.index, db.values * 100, lw=2.4, color="black", ls="--", label="沪深300(基准)")
    ax.fill_between(db.index, db.values * 100, 0, color="black", alpha=0.08)
    style(ax, "⑧ 回撤曲线（9 模型日频）", "策略回撤 -24%~-33% · 基准 -46%")
    ax.legend(fontsize=8.5, ncol=2, loc="lower left", framealpha=0.92)
    ax.set_ylabel("回撤（%）", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig5_drawdown.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig5_drawdown.png")


def main() -> int:
    os.makedirs(FIGS, exist_ok=True)
    c = load_curves()
    print("生成图表:")
    fig_models(c)
    fig_freq(c)
    fig_attribution()
    fig_random()
    fig_drawdown(c)
    print(f"\n全部输出到 {FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

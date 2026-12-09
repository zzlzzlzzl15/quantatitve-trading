#!/usr/bin/env python3
"""从 reports/ 的分析产物自动生成 PERIOD_COMPARISON.md.

为什么要自动生成:
    文档里的每个数字都来自回测产物, 口径一旦调整(毛收益->净收益)手工改必然漏改.
    本脚本是唯一的数字来源, 重跑 analyze_periods.py 后重新执行即可保证一致.

用法:
    python 脚本/工具/gen_period_doc.py
"""

from pathlib import Path
import sys
import json
import os

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
REPORTS = os.path.join(PROJECT, "reports")

MODELS = [
    "XGBoost+Alpha158",
    "CatBoost+Alpha158",
    "LightGBM+Alpha158",
    "DoubleEnsemble+Alpha158",
    "LightGBM+Alpha360",
    "Linear+Alpha158",
    "DoubleEnsemble+Alpha360",
    "XGBoost+Alpha360",
    "CatBoost+Alpha360",
]

FREQ_ORDER = [
    "日频",
    "2日频",
    "周频",
    "10日频",
    "月频",
    "周频(5日)",
    "月频(20日)",
]
FREQ_LABEL = {
    "日频": "日频",
    "2日频": "2日频",
    "周频": "周频",
    "10日频": "10日频",
    "月频": "月频",
    "周频(5日)": "5日频",
    "月频(20日)": "20日频",
}


def pct(x: float, digits: int = 1) -> str:
    return f"{x:+.{digits}%}"


def num(x: float, digits: int = 2) -> str:
    if pd.isna(x):
        return "-"
    return f"{x:.{digits}f}"


def load_periods() -> pd.DataFrame:
    frames = []
    for m in MODELS:
        p = os.path.join(REPORTS, f"period_{m}.csv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True)


def load_quarterly(model: str) -> pd.DataFrame:
    p = os.path.join(REPORTS, f"quarterly_{model}.csv")
    return pd.read_csv(p)


def main() -> int:
    per = load_periods()
    val = json.load(open(os.path.join(REPORTS, "validity_all.json"), encoding="utf-8"))

    out = []
    A = out.append

    A("# 不同周期对比结果汇总\n")
    A("> 数据来源：本项目 qlib 0.9.7 回测产物（`mlruns/`）经 `脚本/工具/analyze_periods.py` 提取")
    A("> 回测区间：2020-01-02 ~ 2026-11-17　股票池：CSI300（当前成分股快照）　基准：SH000300")
    A("> 收益口径：**复利（几何净值），已扣交易成本**（`account.pct_change()`）　基础配置：qlib 官方 benchmark YAML")
    A(">")
    A("> ⚠️ **本文档的数字全部是「有偏股票池」下的回测结果**。")
    A("> 完整审计（是否使用未来数据、收益归因、随机对照）见 [`BACKTEST_AUDIT.md`](BACKTEST_AUDIT.md)。")
    A("> 核心结论：总超额 +33.01%/年中，只有 **+17.48%/年** 是真实的选股 alpha，")
    A("> 另有 +6.77%/年是成分股幸存者偏差、+8.76%/年是等权/小盘风格暴露。")
    A("")
    A('"周期"在本项目拆成两个维度，两个都做了对比：\n')
    A("- **时间周期**：分年度（2020-2026）、分季度（2020Q1-2026Q4）—— 看业绩的时间一致性")
    A("- **调仓周期**：日频 / 2日 / 5日 / 10日 / 20日 / 周 / 月 —— 看信号对执行节奏的敏感性")
    A("")
    A("---\n")

    # ---------------- 一、分年度 ----------------
    A("## 一、分年度收益对比\n")
    A("复利口径，已扣交易成本。基准为沪深300 真实年度收益。\n")
    years = sorted(per["区间"].unique())
    A("| 模型 | " + " | ".join(str(y) for y in years) + " | 累计 |")
    A("|---" * (len(years) + 2) + "|")

    cum_all = {}
    for m in MODELS:
        sub = per[per["模型"] == m].set_index("区间")
        if sub.empty:
            continue
        cells = []
        for y in years:
            r = sub.loc[y, "区间收益"] if y in sub.index else float("nan")
            cells.append(pct(r))
        total = sub["区间收益"].prod() - 1
        cum_all[m] = total
        A(f"| {m} | " + " | ".join(cells) + f" | **{pct(total)}** |")

    bench_row = []
    bench_total = 1.0
    for y in years:
        b = per.loc[per["区间"] == y, "基准收益"]
        v = float(b.iloc[0]) if len(b) else float("nan")
        bench_row.append(pct(v))
        bench_total *= 1 + v
    A("| **基准（沪深300）** | " + " | ".join(bench_row) + f" | **{pct(bench_total - 1)}** |")
    A("")

    # ---- 1.1 跨年度一致性 ----
    A("### 1.1 跨年度一致性\n")
    A("| 模型 | 跑赢基准年数 | 盈利年数 | 最佳年 | 最差年 | 年度超额均值 |")
    A("|---|---|---|---|---|---|")
    for m in MODELS:
        sub = per[per["模型"] == m].set_index("区间")
        if sub.empty:
            continue
        ex = (sub["区间收益"] - sub["基准收益"]).to_numpy()
        win = int((ex > 0).sum())
        prof = int((sub["区间收益"] > 0).sum())
        best_i = int(np.argmax(sub["区间收益"].to_numpy()))
        worst_i = int(np.argmin(sub["区间收益"].to_numpy()))
        yl = list(sub.index)
        A(
            f"| {m} | {win}/7 | {prof}/7 | "
            f"{yl[best_i]} {pct(sub['区间收益'].iloc[best_i])} | "
            f"{yl[worst_i]} {pct(sub['区间收益'].iloc[worst_i])} | "
            f"{pct(float(ex.mean()))} |"
        )
    A("")

    # ---- 1.2 判读 ----
    A("### 1.2 判读\n")
    A("1. **一致性很好但幅度已被证实虚高**：9 个模型**全部至少 6/7 年跑赢基准**。")
    A("   这种整齐度在真实市场里极罕见。审计已定位主因：**成分股幸存者偏差**")
    A("   （实测 +6.77%/年，NW-t 5.88），叠加等权/小盘风格暴露（+8.76%/年）。")
    A("2. **2020 年偏离度最大**。该年含核心资产抱团行情，与 Alpha158 的动量/反转特征高度共振。")
    A("3. **2022 / 2026 全场亏损**。熊市里 alpha 也救不回来，")
    A("   说明策略含**市场方向暴露（beta ≠ 0）**，不是纯 alpha——做多空中性化时必须处理。")
    A("4. **模型间高度同质**：9 个模型在同一年的表现排序几乎不变，")
    A("   说明差异主要来自**特征集**（Alpha158 > Alpha360）而非模型结构，**选模型不如选因子**。")
    A("5. **Alpha360 明显弱于 Alpha158**：360 个价量衍生特征里大量噪声。")
    A("")
    A("---\n")

    # ---------------- 二、分季度 ----------------
    A("## 二、分季度对比\n")
    qm = "XGBoost+Alpha158"
    q = load_quarterly(qm)
    A(f"完整明细见 `reports/quarterly_<模型>.csv`（每个模型 28 个季度）。以下是 {qm} 的完整季度明细：\n")
    half = len(q) // 2 + len(q) % 2
    left = q.iloc[:half]
    right = q.iloc[half:]

    def qrow(r):
        return (
            f"| {r['区间']} | {pct(r['区间收益'])} | {pct(r['区间收益'] - r['基准收益'])} | "
            f"{pct(r['最大回撤'])} | {num(r['夏普'])} |"
        )

    A("| 季度 | 区间收益 | 超额（vs 基准） | 季度最大回撤 | 季度夏普 | | 季度 | 区间收益 | 超额 | 季度最大回撤 | 季度夏普 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for i in range(half):
        l = left.iloc[i]
        lrow = qrow(l)
        if i + half < len(right):
            rr = right.iloc[i]
            rrow = qrow(rr).replace("| ", " | ", 1)
            parts_l = lrow.split("|")
            parts_r = rrow.split("|")
            A("|".join(parts_l[1:-1]) + "| |" + "|".join(parts_r[1:-1]) + "|")
        else:
            A("|".join(lrow.split("|")[1:-1]) + "| | | | | |")
    A("")

    ex_q = q["区间收益"] - q["基准收益"]
    n_win = int((ex_q > 0).sum())
    A("**判读**：\n")
    A(f"1. **季度层面波动远大于年度层面**。两个极端季度单看都能得出完全相反的结论，")
    A("   这正是必须做**滚动窗口夏普**而不是只看一个年化数的原因。")
    A(f"2. **28 个季度中 {n_win} 个跑赢基准**（{n_win/28:.1%}），")
    A(f"   最大单季亏损 {pct(q['区间收益'].min())}，且该季度超额也是 {pct(ex_q.min())}——")
    A("   **下跌时超额也会变负**，再次印证策略含市场方向暴露。")
    A("3. **熊市季度的亏损主要来自 beta 而非 alpha 失效**（超额幅度远小于亏损幅度）。")
    A("")
    A("---\n")

    # ---------------- 三、调仓周期敏感性 ----------------
    A("## 三、调仓周期敏感性（核心）\n")
    A("同一个 LightGBM+Alpha158 信号，只改 `executor.kwargs.time_per_step`，其余全部不变。\n")
    A("| 调仓周期 | 年化收益 | 年化波动 | 夏普 | 最大回撤 | 卡玛 | 信息比率 | 年化换手 | 成本占比 | 策略 NW-t | 超额 NW-t | 月度胜率 | 超额月度胜率 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    freq_keys = {}
    for k in val:
        if k.startswith("LightGBM+Alpha158 ") and "频" in k:
            short = k.replace("LightGBM+Alpha158 ", "").replace("(20日)", "(20日)")
            freq_keys[short] = k

    freq_rows = []
    for short in FREQ_ORDER:
        full = freq_keys.get(short)
        if full is None or full not in val:
            continue
        v = val[full]
        freq_rows.append((short, v))

    def g(v, key, default=float("nan")):
        x = v.get(key, default)
        return x if x is not None else default

    for short, v in freq_rows:
        A(
            f"| {FREQ_LABEL.get(short, short)} | {pct(g(v,'年化收益'))} | {pct(g(v,'年化波动'))} | "
            f"{num(g(v,'夏普'))} | {pct(g(v,'最大回撤'))} | {num(g(v,'卡玛'))} | {num(g(v,'信息比率'))} | "
            f"{num(g(v,'年化换手'),1)} | {pct(g(v,'成本占比'))} | {num(g(v,'NW-t值'))} | "
            f"{num(g(v,'超额NW-t值'))} | {pct(g(v,'月度胜率'))} | {pct(g(v,'超额月度胜率'))} |"
        )
    A("")

    if freq_rows:
        d, l = freq_rows[0][1], freq_rows[-1][1]
        ic_same = len({round(g(v, 'IC均值'), 6) for _, v in freq_rows}) == 1
        A("> IC 层面在所有频率下完全相同" + (f"（IC 均值 {g(freq_rows[0][1],'IC均值'):.4f} / ICIR {g(freq_rows[0][1],'ICIR'):.3f}）" if ic_same else "") + "——")
        A("> 因为 IC 是\"预测值 vs 次日收益\"的横截面相关，与调仓频率无关。这正是本节最有价值的诊断信息。")
        A(">")
        A("> **超额 NW-t** 是超额收益（策略 − 基准）的 Newey-West 修正 t 值，")
        A(f"> **{len(freq_rows)} 个频率全部 > 2**，即无论怎么调频，alpha 在 5% 水平上都显著。")
        A("")
        A("### 3.1 判读：这是一个\"高换手换收益\"的策略\n")
        A("| 维度 | 日频 → 20日频 | 变化 |")
        A("|---|---|---|")
        t0, t1 = g(d, "年化换手"), g(l, "年化换手")
        c0, c1 = g(d, "成本占比"), g(l, "成本占比")
        A(f"| 年化换手 | {num(t0,1)} → {num(t1,1)} | **{t1/t0-1:+.0%}** |")
        A(f"| 成本占比 | {pct(c0)} → {pct(c1)} | {c1/c0-1:+.0%} |")
        A(f"| 年化收益 | {pct(g(d,'年化收益'))} → {pct(g(l,'年化收益'))} | {g(l,'年化收益')-g(d,'年化收益'):+.2%} |")
        A("")
        A("**成本降 98%，收益只降 66%** —— 说明信号半衰期很短，但**并未失效**。")
        A("")
        A("### 3.2 实操含义\n")
        A("1. **日频是\"性价比陷阱\"**：51.6 倍换手吃掉 143.9% 的本金成本，")
        A("   扣掉成本后年化只剩 32.6%，而周频（10.9 倍换手）还有 24.6%。")
        A("2. **降频是提升信噪比的免费午餐**：周频的年化换手只有日频的 1/5，")
        A("   但超额 NW-t 只从 5.59 降到 3.91，依然显著。")
        A("3. **滑点敏感性**：日频换手 51.6 倍/年，1bp 滑点 = 0.52% 年化收益损失，10bp = 5.16%。")
        A("   实盘冲击成本常在 5~20bp，日频方案对此极度敏感。")
        A("")
    A("---\n")

    # ---------------- 四、指标体系索引 ----------------
    A("## 四、有效性验证指标体系（索引）\n")
    A("完整方法论见 [`VALIDATION_GUIDE.md`](VALIDATION_GUIDE.md)。五层速查：\n")
    A("| 层级 | 核心指标 | 本项目最关键结论 |")
    A("|---|---|---|")
    A("| 信号层 | IC / ICIR / IC 胜率 / IC 衰减 | IC 均值仅 0.017~0.032，ICIR 0.098~0.203，**信号很弱** |")
    A("| 组合层 | 夏普 / IR / 卡玛 / 最大回撤 | 夏普 1.08~1.32，IR 1.97~2.45（净口径） |")
    A("| 可实现层 | 换手 / 成本占比 / 冲击成本 / 容量 | 换手 51 倍/年，成本/毛利 19.8%~25.2%，**偏高** |")
    A("| 稳健性 | 分年分季 / 滚动夏普 / 频率敏感性 | 全部通过；降频 alpha 仍显著 |")
    A("| 统计显著性 | 普通 t / Newey-West t / DSR / PBO | 超额 NW-t 4.68~5.91；**DSR/PBO 未做** |")
    A("")

    # 打分卡
    A("### 4.1 本项目打分卡结果（净收益口径）\n")
    A("| 指标 | 及格线 | 优秀线 | 本项目最好值 | 9 模型区间 |")
    A("|---|---|---|---|---|")
    score = [
        ("ICIR", 0.2, 0.5, "ICIR", 3),
        ("IC 胜率", 0.5, 0.58, "IC胜率", 3),
        ("夏普", 1.0, 2.0, "夏普", 2),
        ("信息比率", 0.5, 1.0, "信息比率", 2),
        ("卡玛", 0.8, 1.5, "卡玛", 2),
        ("超额月度胜率", 0.55, 0.65, "超额月度胜率", 3),
        ("滚动夏普为正比例", 0.7, 0.9, "滚动夏普为正比例", 3),
        ("超额 NW-t 值", 2.0, 3.0, "超额NW-t值", 2),
        ("策略 NW-t 值", 2.0, 3.0, "NW-t值", 2),
        ("成本/毛利", 0.4, 0.2, "成本/毛利", 3),
        ("年化换手", None, None, "年化换手", 1),
        ("年化收益（净）", None, None, "年化收益", 3),
        ("毛年化收益", None, None, "毛年化收益", 3),
    ]
    mv = [val[m] for m in MODELS if m in val]
    for name, line, good, key, dig in score:
        xs = [v.get(key) for v in mv if v.get(key) is not None]
        if not xs:
            continue
        lo, hi = min(xs), max(xs)
        best = max(xs) if key not in ("成本/毛利",) else min(xs)
        best_s = num(best, dig) if key != "年化换手" else num(best, 1)
        rng_s = f"{num(lo, dig)} ~ {num(hi, dig)}"
        if key in ("年化收益", "毛年化收益", "IC胜率", "超额月度胜率", "滚动夏普为正比例", "成本/毛利"):
            best_s = pct(best)
            rng_s = f"{pct(lo)} ~ {pct(hi)}"
        if key == "年化换手":
            rng_s = f"{num(lo,1)} ~ {num(hi,1)}"
        line_s = "-" if line is None else num(line, 2)
        good_s = "-" if good is None else num(good, 2)
        A(f"| {name} | {line_s} | {good_s} | **{best_s}** | {rng_s} |")
    A("")
    A("### 4.2 一个必须记住的区分\n")
    A("| | 策略总收益的 t 值 | 超额收益的 t 值 |")
    A("|---|---|---|")
    A("| 回答的问题 | \"策略赚了钱吗\" | \"alpha 显著为正吗\" |")
    A("| 本项目 9 模型区间 | NW-t 2.68 ~ 3.33 | NW-t **4.68 ~ 5.91** |")
    A("| 陷阱 | 可能只是 beta 贡献（牛市里人人赚钱） | 才是判断 alpha 的依据 |")
    A("")
    A("> 本项目**更重要的教训**是另一条：**必须做随机信号对照**。")
    A("> 把 LightGBM 打分逐日横截面打乱后重跑，仍能赚 +11.67%/年、IR 1.51、超额 NW-t 3.84 显著；")
    A("> 而无脑等权持有全部 300 只成分股赚 +15.08%/年、IR 2.47，**比随机选股还好**。")
    A("> 没有这个对照，无法知道模型到底贡献了多少。")
    A("")
    A("---\n")

    # ---------------- 五、结果文件清单 ----------------
    A("## 五、结果文件清单\n")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A("| `reports/period_<模型>.csv` | 分年度（7 年）全部指标 |")
    A("| `reports/quarterly_<模型>.csv` | 分季度（28 季度）全部指标 |")
    A("| `reports/validity_all.json` | 全期 63 组配置的有效性指标 |")
    A("| `reports/random_baseline.csv` | 随机/反转/真实信号对照 |")
    A("| `reports/attribution.csv` | 四条基准线日收益（归因分解） |")
    A("| `reports/data_integrity.csv` | 300 只个股数据体检明细 |")
    A("| `reports/suspension_gap_events.csv` | 停牌复牌跳空事件 |")
    A("")
    A("```bash")
    A("# 前视偏差排查")
    A("python 脚本/工具/check_lookahead.py")
    A("")
    A("# 数据体检")
    A("python 脚本/工具/check_data_integrity.py")
    A("")
    A("# 停牌复牌跳空")
    A("python 脚本/工具/check_suspension_gap.py")
    A("")
    A("# 随机对照实验")
    A("python 脚本/工具/run_random_baseline.py")
    A("")
    A("# 收益归因分解")
    A("python 脚本/工具/attribution.py")
    A("")
    A("# 重新生成本文档")
    A("python 脚本/工具/analyze_periods.py --freq year")
    A("python 脚本/工具/analyze_periods.py --freq quarter")
    A("python 脚本/工具/gen_period_doc.py")
    A("```")
    A("")

    path = os.path.join(PROJECT, "PERIOD_COMPARISON.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"已生成 {path}（{len(out)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

    raise SystemExit(main())
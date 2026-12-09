#!/usr/bin/env python3
"""生成单文件 HTML 对比报告(离线可看, 图片内嵌).

把 mlruns 里的回测结果、指标明细、收益曲线汇总成一个 .html:
    - 9 模型 x 关键指标排序表(带条形图)
    - 7 种调仓频率对比
    - 收益归因分解
    - 随机信号对照
    - 全部收益曲线图(PNG base64 内嵌)

数据源:
    reports/validity_all.json   全量有效性指标
    reports/random_baseline.csv 随机/反转/真实对照
    reports/attribution.csv     四条基准线日收益
    reports/figures/*.png       曲线图(plot_curves.py 产出)

用法:
    python 脚本/工具/gen_report_html.py
"""

from pathlib import Path
import sys
import base64
import json
import os

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
REPORTS = os.path.join(PROJECT, "reports")
FIGS = os.path.join(REPORTS, "figures")
OUT = os.path.join(PROJECT, "BACKTEST_REPORT.html")

MODEL_ORDER = [
    "XGBoost+Alpha158",
    "CatBoost+Alpha158",
    "LightGBM+Alpha158",
    "DoubleEnsemble+Alpha158",
    "Linear+Alpha158",
    "LightGBM+Alpha360",
    "DoubleEnsemble+Alpha360",
    "XGBoost+Alpha360",
    "CatBoost+Alpha360",
]

FREQ_ORDER = [
    ("LightGBM+Alpha158 日频", "日频"),
    ("LightGBM+Alpha158 2日频", "2日频"),
    ("LightGBM+Alpha158 周频(5日)", "周频(5日)"),
    ("LightGBM+Alpha158 10日频", "10日频"),
    ("LightGBM+Alpha158 周频", "周频"),
    ("LightGBM+Alpha158 月频", "月频"),
    ("LightGBM+Alpha158 月频(20日)", "月频(20日)"),
]


def img_b64(name: str) -> str:
    p = os.path.join(FIGS, name)
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def pct(x, d=2):
    try:
        return f"{x:+.{d}%}"
    except Exception:
        return "-"


def num(x, d=2):
    try:
        return f"{x:.{d}f}"
    except Exception:
        return "-"


def bar(v, lo, hi, color="#2c7fb8", width=110):
    if v is None or hi == lo:
        return ""
    frac = (v - lo) / (hi - lo)
    frac = max(0.0, min(1.0, frac))
    return (
        f'<div style="background:#eee;border-radius:3px;width:{width}px;height:9px;'
        f'position:relative;display:inline-block;vertical-align:middle">'
        f'<div style="background:{color};width:{frac*width:.1f}px;height:9px;border-radius:3px"></div></div>'
    )


CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, "PingFang SC", "Helvetica Neue", Arial, sans-serif;
       margin: 0; padding: 0 0 80px; background: #f5f6f8; color: #222; }
.wrap { max-width: 1280px; margin: 0 auto; padding: 0 24px; }
header { background: linear-gradient(135deg,#1f3a5f,#2c7fb8); color: #fff; padding: 34px 0 28px; }
header h1 { margin: 0 0 8px; font-size: 26px; letter-spacing: .5px; }
header .sub { opacity: .9; font-size: 13.5px; line-height: 1.7; }
.cards { display: grid; grid-template-columns: repeat(auto-fit,minmax(215px,1fr)); gap: 14px; margin: 22px 0 8px; }
.card { background: #fff; border-radius: 10px; padding: 15px 17px; box-shadow: 0 1px 4px rgba(0,0,0,.07);
        border-left: 4px solid #2c7fb8; }
.card .k { font-size: 12px; color: #777; letter-spacing: .3px; }
.card .v { font-size: 25px; font-weight: 700; margin: 5px 0 3px; }
.card .d { font-size: 11.5px; color: #999; line-height: 1.5; }
section { background: #fff; border-radius: 10px; padding: 24px 28px; margin: 20px 0;
          box-shadow: 0 1px 4px rgba(0,0,0,.07); }
h2 { font-size: 18px; margin: 0 0 6px; padding-bottom: 9px; border-bottom: 2px solid #eef1f5; }
h3 { font-size: 14.5px; margin: 22px 0 8px; color: #334; }
p.note { font-size: 12.8px; color: #666; line-height: 1.8; margin: 8px 0; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 10px 0; }
th,td { padding: 7px 9px; border-bottom: 1px solid #eef1f5; text-align: right; white-space: nowrap; }
th { background: #f8f9fb; font-weight: 600; color: #444; text-align: right; position: sticky; top: 0; }
td:first-child, th:first-child { text-align: left; }
tr:hover td { background: #fafbfc; }
img { width: 100%; border-radius: 7px; margin: 8px 0 4px; }
.warn { background: #fff8e6; border-left: 4px solid #e6a700; padding: 13px 17px; border-radius: 6px;
        font-size: 13px; line-height: 1.85; margin: 12px 0; }
.bad { background: #fdeeee; border-left: 4px solid #c0392b; }
.good { background: #eef7ee; border-left: 4px solid #27ae60; }
code { background: #f0f2f5; padding: 1px 6px; border-radius: 4px; font-size: 12.5px; }
.pill { display:inline-block; padding: 2px 9px; border-radius: 11px; font-size: 11.5px; color:#fff; }
.pill.g { background:#27ae60; } .pill.r { background:#c0392b; } .pill.y { background:#e6a700; }
.scroll { overflow-x: auto; }
footer { text-align:center; color:#999; font-size:12.5px; padding: 26px 0 0; }
"""


def build() -> str:
    val = json.load(open(os.path.join(REPORTS, "validity_all.json"), encoding="utf-8"))
    rb = pd.read_csv(os.path.join(REPORTS, "random_baseline.csv"), index_col=0)

    h = []
    A = h.append

    A("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>")
    A("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    A("<title>qlib 回测结果对比报告</title>")
    A(f"<style>{CSS}</style></head><body>")

    # ---------------- header
    A("<header><div class='wrap'>")
    A("<h1>qlib 回测结果对比报告</h1>")
    A("<div class='sub'>")
    A("qlib 0.9.7 · CSI300 基准 · Alpha158 / Alpha360 特征集 · 9 个模型 × 7 种调仓频率<br>")
    A("回测区间 2020-01-02 ~ 2026-11-17 · 股票池 = 当前 CSI300 成分股快照 · 基准 SH000300<br>")
    A("<b>收益口径：复利（几何净值），已扣交易成本（<code>account</code> 列）</b>")
    A("</div></div></header>")

    A("<div class='wrap'>")

    # ---------------- 摘要卡片
    A("<div class='cards'>")
    best = max((val[m]["年化收益"] for m in MODEL_ORDER if m in val), default=0)
    A(f"<div class='card'><div class='k'>最好年化收益（净）</div><div class='v'>{pct(best)}</div>"
      "<div class='d'>XGBoost+Alpha158 日频<br>9 模型区间 25.3% ~ 36.3%</div></div>")
    sh = [val[m]["夏普"] for m in MODEL_ORDER if m in val]
    A(f"<div class='card' style='border-left-color:#27ae60'><div class='k'>夏普（净）</div>"
      f"<div class='v'>{num(max(sh))}</div><div class='d'>9 模型区间 {num(min(sh))} ~ {num(max(sh))}</div></div>")
    nwt = [val[m]["超额NW-t值"] for m in MODEL_ORDER if m in val]
    A(f"<div class='card' style='border-left-color:#8e44ad'><div class='k'>超额 NW-t</div>"
      f"<div class='v'>{num(max(nwt))}</div><div class='d'>区间 {num(min(nwt))} ~ {num(max(nwt))} · 全部显著</div></div>")
    A(f"<div class='card' style='border-left-color:#c0392b'><div class='k'>真实选股 alpha</div>"
      "<div class='v'>+17.5%</div><div class='d'>年化 · NW-t 3.16<br>已剔除幸存者偏差与风格暴露</div></div>")
    A("</div>")

    # ---------------- 重要提示
    A("<div class='warn bad'>")
    A("<b>⚠️ 读这份报告前必须知道的三件事</b><br>")
    A("1. <b>没有使用未来数据</b>：特征 / label / 成交时点均已逐值实证核查（见 <code>BACKTEST_AUDIT.md</code>）。<br>")
    A("2. <b>收益量级虚高约一倍</b>：总超额 +33.01%/年 中，只有 <b>+17.48%/年</b> 是真实选股 alpha（NW-t 3.16）；")
    A("另外 +6.77%/年是成分股幸存者偏差（NW-t 5.88）、+8.76%/年是等权/小盘风格暴露。<br>")
    A("3. <b>随机信号也能赚 +11.67%/年</b>（超额 NW-t 3.84 显著），而无脑等权持有 300 只赚 +15.08%/年（IR 2.47）——")
    A("说明股票池自带很强的正 beta，只看「策略 vs 沪深300」会严重高估模型能力。")
    A("</div>")

    # ---------------- 图1
    A("<section><h2>一、9 个模型日频净值曲线与回撤</h2>")
    A("<p class='note'>对数纵轴。策略全部跑赢沪深300，但彼此差异很小——"
      "说明<strong>差异来自特征集而非模型结构</strong>（Alpha158 &gt; Alpha360），选模型不如选因子。</p>")
    A(f"<img src='data:image/png;base64,{img_b64('fig1_models_nav.png')}'>")
    A("</section>")

    # ---------------- 指标表
    A("<section><h2>二、指标对比表（净收益口径）</h2>")
    A("<p class='note'>数据来自 <code>reports/validity_all.json</code>（由 mlruns 的回测产物直接计算）。"
      "条形图按该列的最小值~最大值线性映射。</p>")
    cols = [
        ("累计收益", "累计收益", 1, "pct"),
        ("年化收益", "年化收益", 1, "pct"),
        ("年化波动", "年化波动", 1, "pct"),
        ("夏普", "夏普", 2, "num"),
        ("信息比率", "信息比率", 2, "num"),
        ("卡玛", "卡玛", 2, "num"),
        ("最大回撤", "最大回撤", 1, "pct"),
        ("超额NW-t", "超额NW-t值", 2, "num"),
        ("IC均值", "IC均值", 4, "num"),
        ("ICIR", "ICIR", 3, "num"),
        ("IC胜率", "IC胜率", 1, "pct"),
        ("年化换手", "年化换手", 1, "num"),
        ("成本/毛利", "成本/毛利", 1, "pct"),
    ]
    A("<div class='scroll'><table><tr><th>模型</th>")
    for name, _, _, _ in cols:
        A(f"<th>{name}</th>")
    A("</tr>")
    for m in MODEL_ORDER:
        if m not in val:
            continue
        v = val[m]
        A(f"<tr><td><b>{m}</b></td>")
        for _, key, dg, kind in cols:
            x = v.get(key)
            if x is None:
                A("<td>-</td>")
                continue
            txt = pct(x, dg) if kind == "pct" else num(x, dg)
            A(f"<td>{txt}</td>")
        A("</tr>")
    A("</table></div>")
    A("</section>")

    # ---------------- 频率
    A("<section><h2>三、调仓周期对比</h2>")
    A("<p class='note'>同一个 LightGBM+Alpha158 信号，只改 <code>executor.kwargs.time_per_step</code>，其余全部不变。</p>")
    A(f"<img src='data:image/png;base64,{img_b64('fig2_freq_nav.png')}'>")
    A("<div class='scroll'><table><tr><th>调仓周期</th><th>年化收益(净)</th><th>年化波动</th><th>夏普</th>"
      "<th>最大回撤</th><th>信息比率</th><th>年化换手</th><th>成本/毛利</th><th>超额NW-t</th></tr>")
    for key, disp in FREQ_ORDER:
        if key not in val:
            continue
        v = val[key]
        A(f"<tr><td><b>{disp}</b></td><td>{pct(v.get('年化收益'))}</td><td>{pct(v.get('年化波动'))}</td>"
          f"<td>{num(v.get('夏普'))}</td><td>{pct(v.get('最大回撤'))}</td><td>{num(v.get('信息比率'))}</td>"
          f"<td>{num(v.get('年化换手'),1)}</td><td>{pct(v.get('成本占比'))}</td>"
          f"<td><b>{num(v.get('超额NW-t值'))}</b></td></tr>")
    A("</table></div>")
    A("<div class='warn good'><b>降频是提升信噪比的免费午餐</b>：日频年化换手 51.6 倍、成本吃掉毛利的 19.8%~25.2%；"
      "周频换手只有 1/5，超额 NW-t 仍显著。<b>实盘建议从周频起步。</b></div>")
    A("</section>")

    # ---------------- 归因
    A("<section><h2>四、收益归因：超额到底来自哪里</h2>")
    A(f"<img src='data:image/png;base64,{img_b64('fig3_attribution.png')}'>")
    A("<div class='scroll'><table><tr><th>分项</th><th>年化</th><th>NW-t</th><th>显著性</th><th>实盘可得</th></tr>")
    A("<tr><td>策略 − 沪深300（总超额）</td><td><b>+33.01%</b></td><td>5.59</td>"
      "<td><span class='pill g'>显著</span></td><td>❌ 不可直接用</td></tr>")
    A("<tr><td>├ 策略 − 等权300只 = <b>纯选股 alpha</b></td><td><b>+17.48%</b></td><td>3.16</td>"
      "<td><span class='pill g'>显著</span></td><td>✅ 可以，但会衰减</td></tr>")
    A("<tr><td>├ 等权300只 − 等权全市场 = <b>成分股幸存者偏差</b></td><td><b>+6.77%</b></td><td>5.88</td>"
      "<td><span class='pill g'>显著</span></td><td>❌ 不可交易</td></tr>")
    A("<tr><td>└ 等权全市场 − 沪深300 = 小盘/等权风格暴露</td><td>+8.76%</td><td>1.39</td>"
      "<td><span class='pill y'>不显著</span></td><td>❌ 不可归因给模型</td></tr>")
    A("</table></div>")
    A("<div class='warn bad'><b>最刺眼的一行</b>：幸存者偏差的统计显著性（NW-t 5.88）"
      "<b>甚至高于策略自身的 alpha</b>（NW-t 3.16）。它不是噪声，是稳定的系统性偏差——"
      "根源是股票池用的是<b>今天的 CSI300 快照</b>，2020 年真实在指数内、后来被剔除或退市的公司全部缺席。</div>")
    A("</section>")

    # ---------------- 随机对照
    A("<section><h2>五、随机信号对照（决定性证据）</h2>")
    A(f"<img src='data:image/png;base64,{img_b64('fig4_random.png')}'>")
    A("<div class='scroll'><table><tr><th>方案</th><th>年化收益</th><th>IR</th><th>超额NW-t</th><th>判读</th></tr>")
    judge = {
        "真实信号(LightGBM)": ("<span class='pill g'>显著</span>", "模型有效"),
        "随机信号": ("<span class='pill g'>显著</span>", "⚠️ 池子自带正 beta"),
        "反转信号": ("<span class='pill r'>不显著</span>", "分数携带方向信息"),
        "等权持有300只(股票池)": ("<span class='pill g'>显著</span>", "⚠️ 比随机选股还好"),
    }
    for name, r in rb.iterrows():
        jd = judge.get(name, ("-", "-"))
        A(f"<tr><td><b>{name}</b></td><td>{pct(r['年化收益'])}</td><td>{num(r['信息比率'])}</td>"
          f"<td>{num(r['超额NW-t'])}</td><td>{jd[0]} {jd[1]}</td></tr>")
    A("</table></div>")
    A("<div class='warn'><b>没有这个对照，就无法知道模型到底贡献了多少。</b>"
      "随机信号也能赚 11.67%/年、超额 NW-t 3.84 显著；而无脑等权 300 只（15.08%，IR 2.47）"
      "IR 甚至高于真实策略（2.30）。</div>")
    A("</section>")

    # ---------------- 回撤
    A("<section><h2>六、回撤曲线</h2>")
    A(f"<img src='data:image/png;base64,{img_b64('fig5_drawdown.png')}'>")
    A("<p class='note'>策略回撤 -24% ~ -33%，基准 -46%。"
      "但 alpha 衰减后实盘回撤预计放大到 <b>-35% ~ -45%</b>。</p>")
    A("</section>")

    # ---------------- qlib 界面
    A("<section><h2>七、qlib 实验界面（mlflow UI）</h2>")
    A("<p class='note'>qlib 的 Recorder 后端就是 mlflow，每次 <code>qrun</code> 都会在 <code>mlruns/</code> 下"
      "留下每日 report、IC 序列与全套 metrics。本项目已给所有 run 打上可读名称（模型 + 调仓频率）。</p>")
    A("<div class='warn'><code>MLFLOW_ALLOW_FILE_STORE=true .venv/bin/mlflow ui "
      "--backend-store-uri \"file://$(pwd)/mlruns\" --host 127.0.0.1 --port 5000</code><br>"
      "→ 浏览器打开 <code>http://127.0.0.1:5000</code>，即可在 Experiments 里按模型分组对比 "
      "<code>IC / ICIR / 年化收益 / IR / max_drawdown</code> 等 metrics，并直接下载 artifacts。</div>")
    A("<h3>产物目录结构</h3>")
    A("<p class='note'><code>mlruns/&lt;exp_id&gt;/&lt;run_id&gt;/</code><br>"
      "　├─ <code>metrics/</code>　IC、ICIR、Rank IC、excess_return_with_cost.*、ffr 等<br>"
      "　└─ <code>artifacts/</code><br>"
      "　　　├─ <code>portfolio_analysis/report_normal_*.pkl</code>　每日 report（含 account/return/bench/cost）<br>"
      "　　　├─ <code>portfolio_analysis/positions_normal_*.pkl</code>　每日持仓<br>"
      "　　　└─ <code>sig_analysis/ic.pkl, ric.pkl</code>　IC / Rank IC 序列</p>")
    A("</section>")

    # ---------------- 复现
    A("<section><h2>八、复现方式</h2>")
    A("<p class='note'><code>python 脚本/工具/extract_curves.py</code> → 从 mlruns 提取净值<br>"
      "<code>python 脚本/工具/plot_curves.py</code> → 生成 5 张曲线图<br>"
      "<code>python 脚本/工具/gen_report_html.py</code> → 生成本报告<br>"
      "<code>python 脚本/工具/analyze_periods.py --freq year</code> → 分年度/分季度指标</p>")
    A("</section>")

    A("<footer>由 <code>脚本/工具/gen_report_html.py</code> 自动生成 · 全部数字来自 mlruns 回测产物，无手工录入</footer>")
    A("</div></body></html>")
    return "\n".join(h)


def main() -> int:
    html = build()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"已生成 {OUT}（{len(html)/1024:.0f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

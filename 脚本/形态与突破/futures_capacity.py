"""期货策略的**可实现层**体检 —— 容量、有效持仓数、集中度。

## 为什么做这个

`VALIDATION_GUIDE.md` 第 22/23 条把"容量限制"和"有效持仓数 (1/HHI)"列为
**最容易被忽略**的指标。本仓的股票策略 (qlib Alpha158) 在这两项上已有明显短板:
换手 51 倍/年、累计成本/毛利 20~25%、有效持仓数 49/50 (但池子只有 50 只)。

期货策略的回测报告里没有这两项的量化 —— 只在"已知局限"里定性说了
"品种池中位成交量 ≥ 2 万手, 但头部品种差异巨大, 需分层计算容量"。

本脚本把这两项补上。

## 关键结果 (2026-12-08)

| 指标 | 值 | 含义 |
|---|---:|---|
| 有效持仓数 (1/HHI) 中位 | **8.3** | 远低于股票策略的 49 |
| Top5 权重中位 | **62.0%** | 股票策略是 11.6% |
| 2019+ (OOS 段) 有效持仓数 | 13~18 | 品种池从 16 扩到 67 之后才分散开 |
| 2010-2013 有效持仓数 | ~5 | 当时只有 16 个沪市品种, 极度集中 |
| 收益集中度 | 最好 5 个月贡献 **16.1%** | 比股票策略好很多 |

**结论: 期货策略的收益来源是"少数几个品种的高确信度押注", 不是分散化组合。**
这与 qlib 那种"50 只等权"的结构完全不同 —— 评估和实盘都要按这个来。

## 输出

`reports/futures/capacity_report.json`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

FUT = ROOT / "reports" / "futures"
PANEL = ROOT / "data" / "futures_cn_1d" / "panel"

# 主力合约乘数 (张/手) —— 用于把成交量换算成成交额
# 来源: 交易所合约规格 (只列面板里出现的主流品种)
MULTIPLIER = {
    "IF": 300, "IH": 300, "IC": 200, "IM": 200,
    "T": 10000, "TF": 10000, "TS": 20000,
    "RB": 10, "HC": 10, "I": 100, "J": 100, "JM": 60, "SF": 5,
    "SM": 5, "CU": 5, "AL": 5, "ZN": 5, "NI": 1, "SN": 1, "AU": 1000,
    "AG": 15, "PB": 5, "RU": 10, "FU": 10, "BU": 10, "SP": 10, "A": 10,
    "M": 10, "Y": 10, "P": 10, "C": 10, "CS": 10, "RM": 10, "SR": 10,
    "CF": 5, "TA": 5, "MA": 10, "FG": 20, "SA": 20, "UR": 20,
    "L": 10, "V": 10, "PP": 5, "EG": 10, "EB": 5, "PG": 20, "LPG": 20,
    "SC": 1000, "FU_O": 10, "BR": 5, "OI": 10, "SH": 30, "PX": 5,
    "SH2409": 30, "EC": 50, "AP": 10, "CJ": 5, "NR": 10, "PK": 10,
    "PF": 5, "LH": 10, "PL": 5, "PR": 10, "PS": 5, "JD": 10, "LH2409": 10,
    "TA2409": 5,
}


def load_weights() -> pl.DataFrame:
    w = pl.read_csv(FUT / "target_weights.csv")
    if w.schema.get("date") != pl.Date:
        w = w.with_columns(pl.col("date").str.to_date(strict=False))
    return w


def effective_positions(w: pl.DataFrame) -> pl.DataFrame:
    cols = [c for c in w.columns if c != "date"]
    rows = []
    for r in w.iter_rows(named=True):
        ws = np.array([abs(r[c] or 0.0) for c in cols], dtype=float)
        gross = ws.sum()
        if gross <= 0:
            continue
        p = ws / gross
        p = p[p > 1e-9]
        if p.size == 0:
            continue
        rows.append({
            "date": r["date"],
            "有效持仓数": 1.0 / float((p ** 2).sum()),
            "Top5权重": float(np.sort(p)[-5:].sum()),
            "非零品种数": int(p.size),
        })
    return pl.DataFrame(rows)


def main() -> int:
    out: dict = {}
    print("=" * 80)
    print("期货策略 —— 可实现层体检 (有效持仓数 / 集中度 / 容量)")
    print("=" * 80)

    # ── 1. 有效持仓数 ──
    w = load_weights()
    eff = effective_positions(w)
    nz = eff.filter(pl.col("非零品种数") > 0)
    print(f"\n── 1. 有效持仓数 (1/HHI) ──")
    print(f"  样本 {nz.height} 天 ({nz['date'].min()} ~ {nz['date'].max()})")
    print(f"  有效持仓数: 最小 {nz['有效持仓数'].min():.1f} | "
          f"中位 {nz['有效持仓数'].median():.1f} | 最大 {nz['有效持仓数'].max():.1f}")
    print(f"  Top5 权重:  中位 {nz['Top5权重'].median():.1%} | "
          f"最大 {nz['Top5权重'].max():.1%}")
    print(f"  → 对照股票策略 (qlib Alpha158): 有效持仓数 49.1~49.4 / 50 只, "
          f"Top5 权重 11.6~11.9%")

    yearly = nz.with_columns(pl.col("date").dt.year().alias("y")).group_by("y").agg([
        pl.col("有效持仓数").median().alias("有效持仓数"),
        pl.col("非零品种数").median().alias("非零品种"),
        pl.col("Top5权重").median().alias("Top5"),
    ]).sort("y")
    print("\n  逐年:")
    for r in yearly.iter_rows(named=True):
        print(f"    {r['y']}: 有效持仓数 {r['有效持仓数']:>5.1f} | "
              f"非零品种 {r['非零品种']:>3.0f} | Top5 权重 {r['Top5']:>6.1%}")
    out["有效持仓数"] = {
        "全样本中位": float(nz["有效持仓数"].median()),
        "全样本最小": float(nz["有效持仓数"].min()),
        "全样本最大": float(nz["有效持仓数"].max()),
        "Top5权重中位": float(nz["Top5权重"].median()),
        "Top5权重最大": float(nz["Top5权重"].max()),
        "逐年": yearly.to_dicts(),
    }

    # ── 2. 收益集中度 ──
    m = pl.read_csv(FUT / "monthly_returns.csv")
    r = m["月收益"].to_numpy().astype(float)
    rs = np.sort(r)[::-1]
    total = r.sum()
    print(f"\n── 2. 收益集中度 (203 个月) ──")
    print(f"  月胜率 {(r>0).mean():.2%} | 月度均值 {r.mean():+.3%}")
    print(f"  最好 5 个月: {', '.join(f'{x:+.1%}' for x in rs[:5])}")
    print(f"  → 占总收益的 {rs[:5].sum()/total:.1%} (总收益 {total:+.1%})")
    print(f"  → 对照股票策略: qlib 月度收益偏度显著为负, 收益集中度更差")
    out["收益集中度"] = {
        "月胜率": float((r > 0).mean()),
        "最好5个月": [float(x) for x in rs[:5]],
        "占总收益比例": float(rs[:5].sum() / total),
        "总收益": float(total),
    }

    # ── 3. 容量 ──
    print(f"\n── 3. 容量测算 (按品种日均成交额) ──")
    liq_path = PANEL / "liquidity.csv"
    if not liq_path.exists():
        print("  ⚠️  没有 liquidity.csv, 容量测算跳过")
    else:
        # ⚠️ liquidity.csv 带 UTF-8 BOM → 必须用 utf-8-sig 读, 否则列名是 "﻿stem"
        liq = pl.read_csv(liq_path, encoding="utf-8-sig")
        close_wide_path = PANEL / "close_wide.csv"
        if close_wide_path.exists():
            # 用**该品种自己的最后一个有效收盘价** (不能只看最后一行 ——
            # 新上市/已退市的品种在最后一行可能是 null 或已停更)。
            close = pl.read_csv(close_wide_path)
            price_by_stem: dict[str, float] = {}
            for stem in liq["stem"].to_list():
                if stem not in close.columns:
                    continue
                ser = close[stem].drop_nulls()
                if ser.is_empty():
                    continue
                px = float(ser[-1])
                if np.isfinite(px) and px > 0:
                    price_by_stem[stem] = px
            rows = []
            for r_ in liq.iter_rows(named=True):
                stem = r_["stem"]
                vol = r_["median_volume"]
                px = price_by_stem.get(stem)
                if px is None or not vol or vol <= 0:
                    continue
                mult = MULTIPLIER.get(stem, 1)
                rows.append({"stem": stem, "adv_手": float(vol), "价格": px,
                              "乘数": mult, "adv_元": float(vol) * px * mult,
                              "liquid": bool(r_["liquid"])})
            adv = pl.DataFrame(rows).sort("adv_元", descending=True)
            print(f"  品种数 {adv.height} (其中 liquid=True {int(adv['liquid'].sum())}) | "
                  f"日均成交额(元) 中位 {adv['adv_元'].median():,.0f} | "
                  f"最小 {adv['adv_元'].min():,.0f}")
            print("\n  流动性最差的 5 个 (组合若持有它们, 容量受限):")
            for r_ in adv.tail(5).iter_rows(named=True):
                print(f"    {r_['stem']:<4} ADV {r_['adv_元']:>16,.0f} 元 "
                      f"({r_['adv_手']:>10,.0f} 手 × {r_['价格']:>9,.1f} × {r_['乘数']})"
                      f"  liquid={r_['liquid']}")
            liqd = adv.filter(pl.col("liquid"))
            print(f"\n  {'资金规模':>12} {'单品种最大敞口':>16} "
                  f"{'占中位品种ADV':>14} {'占最小流动品种ADV':>18}")
            cap = {}
            for capital in (100_000, 1_000_000, 5_000_000, 20_000_000, 100_000_000):
                # 单品种最大敞口 = 总资金 × Top5 权重中位 (组合并非均分)
                top5 = float(nz["Top5权重"].median())
                max_pos = capital * top5
                med_adv = float(liqd["adv_元"].median())
                min_adv = float(liqd["adv_元"].min())
                cap[f"{capital:,}"] = {
                    "单品种最大敞口": max_pos,
                    "占中位品种ADV": max_pos / med_adv,
                    "占最小流动品种ADV": max_pos / min_adv,
                }
                print(f"  {capital:>12,} {max_pos:>16,.0f} "
                      f"{max_pos/med_adv:>13.3%} {max_pos/min_adv:>17.2%}")
            print("\n  注: 冲击成本的常用经验阈值是单笔占日均成交额的 1%~5%。")
            print("      上面按 Top5 权重中位 62% 算**单个品种的最大敞口**。")
            print("      组合实际还受保证金约束 (期货杠杆 5~15x)。")
            out["容量"] = cap
            out["品种ADV元"] = {
                "最大": float(adv["adv_元"].max()),
                "中位": float(adv["adv_元"].median()),
                "最小": float(adv["adv_元"].min()),
                "最小流动性品种": adv["adv_元"].min() and adv.tail(1)["stem"][0],
            }
        else:
            print("  ⚠️  缺 close_wide.csv, 跳过")

    print(f"\n── 汇总 ──")
    print(f"  有效持仓数中位 {out['有效持仓数']['全样本中位']:.1f} "
          f"(2019+ 约 13~18, 2010-2013 只有 ~5)")
    print(f"  Top5 权重中位 {out['有效持仓数']['Top5权重中位']:.1%} "
          f"(股票策略 11.6%)")
    print(f"  收益集中: 最好 5 个月贡献 "
          f"{out['收益集中度']['占总收益比例']:.1%}")
    if "品种ADV元" in out:
        print(f"  品种日均成交额: 中位 {out['品种ADV元']['中位']:,.0f} 元, "
              f"最小 {out['品种ADV元']['最小']:,.0f} 元")

    (FUT / "capacity_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存 {FUT / 'capacity_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

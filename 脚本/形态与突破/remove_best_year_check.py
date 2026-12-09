"""稳健性检查: 剔除表现最好的一年。

## 为什么要有这个检查项

本仓之前发现 4 次过拟合, 都是**参数挑出来的** (动量 / 持有期 / 波动阈值 / 个股形态),
用 walk-forward 就能抓到。

2026-12-08 做"板块轮动"时发现第 5 种, 也是**参数完全没挑**的那种:

    规则事先固定 (S2/S3 底部区域 + 板块突破 + 大盘共振), 不含任何可调参数。
    逐年一致性 4/5, t=+27.97, 随机对照 100% 分位 —— 全都"通过"。
    但板块突破后的 10 日收益, **93% 来自 2024 年 9 月那一波**:
        2024: n=3818 均值 +6.608% 胜率 79.1% → 贡献 +252.3
        其余 4 年: n=9297 均值 +0.205% 胜率 50.8% → 贡献 +19.0
    剔除 2024 后, 相对基线的增量从 +1.19pp 塌到 +0.31pp。

**这是"时段挑出来的"过拟合** —— 样本期恰好包含一段极端行情。
walk-forward 抓不到它, 因为每一折的样本里都还有 2024。

## 所以: 所有"逐年"策略都要加这一关

    剔除最好的一年后 → 增量/收益还剩多少?

判据 (建议):
    - 剩余收益 ≥ 原收益的 50%  →  通过
    - 剩余收益转负            →  判定为时段依赖, 不予采用

## 用法

    from quantlab.patterns.remove_best_year_check import check_remove_best_year
    r = check_remove_best_year({2022: 0.05, 2023: 0.02, 2024: 0.60, 2025: 0.01})
    print(r["通过"], r["剔除后均值"], r["说明"])
"""
from __future__ import annotations

from typing import Mapping


def check_remove_best_year(
    yearly: Mapping[int, float],
    *,
    min_keep_ratio: float = 0.5,
    label: str = "",
) -> dict:
    """剔除表现最好的一年后, 检查结论是否还成立。

    参数
    ----
    yearly : {年份: 该年收益}
    min_keep_ratio : 剔除后至少要保留原收益的比例 (默认 50%)
    label : 用于说明文字

    返回
    ----
    dict: 含"通过"/"剔除后均值"/"原始均值"/"说明"
    """
    vals = {y: v for y, v in yearly.items() if v == v}
    if len(vals) < 3:
        return {"通过": None, "说明": f"{label} 年份太少, 无法做剔除检验",
                "原始均值": None, "剔除后均值": None, "剔除年": None}
    orig = sum(vals.values()) / len(vals)
    best_year = max(vals, key=lambda y: vals[y])
    rest = {y: v for y, v in vals.items() if y != best_year}
    keep = sum(rest.values()) / len(rest)
    ratio = (keep / orig) if abs(orig) > 1e-12 else 0.0
    ok = keep > 0 and ratio >= min_keep_ratio
    if orig <= 0:
        ok = False
        note = f"原始均值已为负 ({orig:+.4f})"
    elif ratio < min_keep_ratio:
        note = (f"剔除 {best_year} 年后只剩 {keep:+.4f} "
                f"(原 {orig:+.4f} 的 {ratio:.0%}) —— 时段依赖")
    else:
        note = (f"剔除 {best_year} 年后仍有 {keep:+.4f} "
                f"(原 {orig:+.4f} 的 {ratio:.0%})")
    return {"通过": bool(ok), "原始均值": orig, "剔除后均值": keep,
            "剔除年": best_year, "保留比例": ratio, "说明": note, "标签": label}


def format_check(result: Mapping) -> str:
    """把检查结果格式化成一行, 便于写进报告。"""
    if result.get("通过") is None:
        return f"⚠️ {result.get('说明', '无法检验')}"
    mark = "✅" if result["通过"] else "❌"
    return f"{mark} {result.get('说明', '')}"

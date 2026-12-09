"""L1: 机械判据审计 —— 用教科书几何判据逐条验证检测器输出。

## 为什么这是最快的标注路径

标注集的难点是"什么是双底"没有客观标准。**但"检测器输出的这个形态是否满足
教科书判据"是客观的** —— 我们可以逐条机械验证:

- 双底: 两底价差 < 容差 AND 颈线 = 中间反弹高点 AND 突破收盘 > 颈线 × 1.01
- 三角形: 持平边的**所有**触点在 ±3% 内 AND 颈线斜率 ≈ 0
- 头肩: 头比两肩更极端 AND 两肩对称 AND 颈线连两个反弹高点

不满足 → **自动标为负例** (客观、可复现、秒级)。
满足 → 送人工抽检 (L4) 或作为弱监督正例。

## 输出

`data/pattern_labels_l1.parquet`:
每条事件一个 label ∈ {pass, fail_<判据名>} + 逐判据明细

## 局限 (必须知道)

- 只能标"是否满足教科书判据", **不能**标"是否是真实形态" (主观)
- 判据本身可能过严或过松 → 需用 L4 人工标注校准
- 这是**标注工具**, 不是最终标签
"""
from __future__ import annotations
import sys

import json
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
EVENTS = ROOT / "external/tick-stock-panel/data/ext_data/ext_sector_pattern_history/part.parquet"
KLINE = ROOT / "data/sector_index/daily.parquet"
OUT = ROOT / "data/pattern_labels_l1.parquet"

# ── 教科书判据阈值 ──
PRICE_TOL = 0.03          # 持平边容差: 所有触点在 ±3% 内
BREAKOUT_TOL = 0.01       # 突破幅度: 收盘 > 颈线 × 1.01
SHOULDER_SYM = 0.05       # 两肩对称容差
HEAD_EXTREME = 0.01       # 头必须比肩极端至少 1%


def parse_points(raw) -> list[dict]:
    if not raw:
        return []
    try:
        arr = json.loads(raw) if isinstance(raw, str) else raw
        return arr if isinstance(arr, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def audit_double(points, neck, breakout, direction_is_bottom) -> tuple[bool, list[str]]:
    """双底/双顶: 两底价差小 + 颈线在中间极值 + 突破幅度足够。"""
    fails = []
    lows = [p["price"] for p in points if p["role"] in ("底1", "底2", "顶1", "顶2")]
    mids = [p["price"] for p in points if "中间" in p["role"]]

    if len(lows) != 2:
        fails.append(f"极值点数={len(lows)}(应=2)")
    else:
        spread = abs(lows[0] - lows[1]) / max(max(lows), 1e-9)
        if spread > PRICE_TOL:
            fails.append(f"两极值价差{spread*100:.2f}%>{PRICE_TOL*100:.0f}%")
    if len(mids) != 1:
        fails.append(f"中间极值点数={len(mids)}(应=1)")
    elif neck > 0:
        # 颈线应等于中间反弹高点 (底部) 或中间回撤低点 (顶部)
        if abs(mids[0] - neck) / max(neck, 1e-9) > 0.005:
            fails.append(f"颈线{neck:.2f}≠中间极值{mids[0]:.2f}")
    if neck > 0:
        if direction_is_bottom:
            if breakout < neck * (1 + BREAKOUT_TOL):
                fails.append(f"突破价{breakout:.2f}<颈线×{1+BREAKOUT_TOL:.2f}(未有效突破)")
        else:
            if breakout > neck * (1 - BREAKOUT_TOL):
                fails.append(f"跌破价{breakout:.2f}>颈线×{1-BREAKOUT_TOL:.2f}(未有效跌破)")
    return not fails, fails


def audit_triangle(points, neck, slope, direction_is_bottom) -> tuple[bool, list[str]]:
    """三角形: 持平边的**所有**触点在容差内 + 颈线斜率≈0。

    ⚠️ 这是当前检测器最严重的失败点: 实测上升三角形只有 59.9% 颈线近水平,
    因为检测器只要 2 个触点接近就判"持平边", 不管第 3 个是否破坏结构。
    """
    fails = []
    if direction_is_bottom:
        flat = [p["price"] for p in points if p["role"] == "高点"]   # 上升三角形: 高点持平
    else:
        flat = [p["price"] for p in points if p["role"] == "低点"]   # 下降三角形: 低点持平
    tilted = [p["price"] for p in points if p["role"] == ("低点" if direction_is_bottom else "高点")]

    if len(flat) < 2:
        fails.append(f"持平边触点={len(flat)}(应≥2)")
    else:
        spread = max(flat) / min(flat) - 1
        if spread > PRICE_TOL:
            fails.append(f"持平边触点价差{spread*100:.2f}%>{PRICE_TOL*100:.0f}%(阻力/支撑线未形成)")
    if len(tilted) < 2:
        fails.append(f"倾斜边触点={len(tilted)}(应≥2)")
    else:
        # 倾斜边应单调 (上升三角形的低点抬升)
        if direction_is_bottom and tilted[-1] <= tilted[0]:
            fails.append(f"低点未抬升({tilted[0]:.2f}→{tilted[-1]:.2f})")
        if not direction_is_bottom and tilted[-1] >= tilted[0]:
            fails.append(f"高点未降低({tilted[0]:.2f}→{tilted[-1]:.2f})")
    # 颈线必须近水平
    if neck > 0 and abs(slope) > neck * 0.0005:
        fails.append(f"颈线斜率{slope:.4f}/根 过大(三角形颈线应水平)")
    return not fails, fails


def audit_wedge(points, neck, slope, direction_is_bottom) -> tuple[bool, list[str]]:
    """楔形: 两边都倾斜且**收敛** (高点斜率 < 低点斜率)。"""
    fails = []
    hi = [p["price"] for p in points if p["role"] == "高点"]
    lo = [p["price"] for p in points if p["role"] == "低点"]
    if len(hi) < 2 or len(lo) < 2:
        fails.append(f"触点不足(高{len(hi)}/低{len(lo)})")
        return False, fails
    hi_span = hi[-1] - hi[0]
    lo_span = lo[-1] - lo[0]
    if direction_is_bottom:
        # 上升楔形: 高低点都抬升, 但高点抬升更慢 (收敛)
        if not (hi_span > 0 and lo_span > 0):
            fails.append(f"高低点未同向抬升(高{hi_span:+.2f}/低{lo_span:+.2f})")
        elif hi_span >= lo_span:
            fails.append(f"未收敛(高点+{hi_span:.2f} ≥ 低点+{lo_span:.2f})")
    else:
        if not (hi_span < 0 and lo_span < 0):
            fails.append(f"高低点未同向降低(高{hi_span:+.2f}/低{lo_span:+.2f})")
        elif abs(hi_span) <= abs(lo_span):
            fails.append(f"未收敛(|高|{abs(hi_span):.2f} ≤ |低|{abs(lo_span):.2f})")
    return not fails, fails


def audit_head_shoulder(points, neck, breakout, direction_is_bottom) -> tuple[bool, list[str]]:
    """头肩: 头比两肩极端 + 两肩对称 + 颈线连两个颈线点。"""
    fails = []
    shoulders = [p["price"] for p in points if p["role"] in ("左肩", "右肩")]
    head = [p["price"] for p in points if p["role"] == "头"]
    necks = [p["price"] for p in points if p["role"].startswith("颈线点")]
    if len(shoulders) != 2 or len(head) != 1:
        fails.append(f"结构不完整(肩{len(shoulders)}/头{len(head)})")
        return False, fails
    h, s1, s2 = head[0], shoulders[0], shoulders[1]
    if direction_is_bottom:
        if not (h < s1 * (1 - HEAD_EXTREME) and h < s2 * (1 - HEAD_EXTREME)):
            fails.append(f"头{h:.2f}未显著低于两肩({s1:.2f}/{s2:.2f})")
    else:
        if not (h > s1 * (1 + HEAD_EXTREME) and h > s2 * (1 + HEAD_EXTREME)):
            fails.append(f"头{h:.2f}未显著高于两肩({s1:.2f}/{s2:.2f})")
    sym = abs(s1 - s2) / max(max(s1, s2), 1e-9)
    if sym > SHOULDER_SYM:
        fails.append(f"两肩不对称{sym*100:.2f}%>{SHOULDER_SYM*100:.0f}%")
    if len(necks) != 2:
        fails.append(f"颈线点数={len(necks)}(应=2)")
    if neck > 0:
        if direction_is_bottom and breakout < neck * (1 + BREAKOUT_TOL):
            fails.append(f"突破价{breakout:.2f}未站上颈线{neck:.2f}")
        if not direction_is_bottom and breakout > neck * (1 - BREAKOUT_TOL):
            fails.append(f"跌破价{breakout:.2f}未跌破颈线{neck:.2f}")
    return not fails, fails


def audit_triple(points, neck, breakout, direction_is_bottom) -> tuple[bool, list[str]]:
    """三尊底/三重顶: 三个极值接近 + 颈线在两个反弹点。"""
    fails = []
    ex = [p["price"] for p in points if p["role"] in ("底1", "底2", "底3", "顶1", "顶2", "顶3")]
    rebs = [p["price"] for p in points if "反弹" in p["role"] or "回撤" in p["role"]]
    if len(ex) != 3:
        fails.append(f"极值点数={len(ex)}(应=3)")
    else:
        spread = max(ex) / min(ex) - 1
        if spread > PRICE_TOL * 2:
            fails.append(f"三极值价差{spread*100:.2f}%>{PRICE_TOL*2*100:.0f}%")
    if len(rebs) < 2:
        fails.append(f"反弹/回撤点数={len(rebs)}(应≥2)")
    if neck > 0:
        if direction_is_bottom and breakout < neck * (1 + BREAKOUT_TOL):
            fails.append(f"突破价{breakout:.2f}未站上颈线{neck:.2f}")
        if not direction_is_bottom and breakout > neck * (1 - BREAKOUT_TOL):
            fails.append(f"跌破价{breakout:.2f}未跌破颈线{neck:.2f}")
    return not fails, fails


def audit_v(points, neck, breakout, direction_is_bottom) -> tuple[bool, list[str]]:
    """V形反转: 单一尖锐极值 + 反弹幅度足够 + 突破颈线。"""
    fails = []
    # ⚠️ 角色名带空格: "V 型底" / "倒 V 顶" (检测器命名不统一, 已踩坑)
    trough = [p["price"] for p in points
              if p["role"].replace(" ", "") in ("V型底", "倒V顶")]
    if len(trough) != 1:
        fails.append(f"极值点数={len(trough)}(应=1)")
    if neck > 0:
        if direction_is_bottom and breakout < neck * (1 + BREAKOUT_TOL):
            fails.append(f"突破价{breakout:.2f}未站上颈线{neck:.2f}")
        if not direction_is_bottom and breakout > neck * (1 - BREAKOUT_TOL):
            fails.append(f"跌破价{breakout:.2f}未跌破颈线{neck:.2f}")
    return not fails, fails


def audit_cup_handle(points, neck, breakout, direction_is_bottom) -> tuple[bool, list[str]]:
    """杯状带柄: 杯底在两肩之下 + 柄底高于杯底 + 突破颈线。

    ⚠️ 检测器把杯沿标成"左肩/右肩" —— 语义上不是头肩的肩, 只是沿用角色名。
    """
    fails = []
    rim = [p["price"] for p in points if p["role"] in ("左肩", "右肩")]
    cup = [p["price"] for p in points if p["role"] == "杯底"]
    handle = [p["price"] for p in points if p["role"] == "柄底"]
    if len(rim) != 2 or len(cup) != 1 or len(handle) != 1:
        fails.append(f"结构不完整(沿{len(rim)}/杯底{len(cup)}/柄底{len(handle)})")
        return False, fails
    c, hnd = cup[0], handle[0]
    if not (c < min(rim) * (1 - HEAD_EXTREME)):
        fails.append(f"杯底{c:.2f}未显著低于杯沿({min(rim):.2f})")
    if hnd <= c:
        fails.append(f"柄底{hnd:.2f}未高于杯底{c:.2f}")
    sym = abs(rim[0] - rim[1]) / max(max(rim), 1e-9)
    if sym > SHOULDER_SYM:
        fails.append(f"两沿不对称{sym*100:.2f}%")
    if neck > 0 and breakout < neck * (1 + BREAKOUT_TOL):
        fails.append(f"突破价{breakout:.2f}未站上颈线{neck:.2f}")
    return not fails, fails


def audit_rounding(points, neck, breakout, direction_is_bottom) -> tuple[bool, list[str]]:
    """圆弧底/顶: 检测器只给起点/终点, 无中间关键点 —— 本身信息不足。"""
    fails = []
    if len(points) < 3:
        fails.append(f"构成点仅{len(points)}个(圆弧需要多点拟合弧线)")
    if neck > 0:
        if direction_is_bottom and breakout < neck * (1 + BREAKOUT_TOL):
            fails.append(f"突破价{breakout:.2f}未站上颈线{neck:.2f}")
        if not direction_is_bottom and breakout > neck * (1 - BREAKOUT_TOL):
            fails.append(f"跌破价{breakout:.2f}未跌破颈线{neck:.2f}")
    return not fails, fails


AUDITORS = {
    "杯状带柄": audit_cup_handle,
    "圆弧底": audit_rounding, "圆弧顶": audit_rounding,
    "潜伏底": audit_rounding,
    "双底": audit_double, "双顶": audit_double,
    "三尊底": audit_triple, "三重顶": audit_triple,
    "头肩底": audit_head_shoulder, "倒头肩": audit_head_shoulder,
    "上升三角形": audit_triangle, "下降三角形": audit_triangle,
    "上升楔形": audit_wedge, "下降楔形": audit_wedge,
    "V形反转": audit_v, "倒V形反转": audit_v,
}


def main() -> int:
    ev = pl.read_parquet(EVENTS)
    print(f"审计 {ev.height} 个事件\n")

    rows = []
    for r in ev.iter_rows(named=True):
        pat = r["形态"]
        aud = AUDITORS.get(pat)
        pts = parse_points(r["构成点"])
        if aud is None:
            rows.append({"形态": pat, "label": "no_auditor", "fails": ""})
            continue
        is_bottom = str(r["方向"]).startswith("底部")
        neck = float(r["颈线"] or 0)
        bo = float(r["突破价"] or 0)
        slope = float(r["颈线斜率"] or 0)
        if aud in (audit_triangle, audit_wedge):
            ok, fails = aud(pts, neck, slope, is_bottom)
        else:
            ok, fails = aud(pts, neck, bo, is_bottom)
        rows.append({
            "形态": pat,
            "label": "pass" if ok else "fail",
            "fails": "; ".join(fails),
        })

    df = pl.DataFrame(rows)
    print("=== L1 机械判据审计结果 ===\n")
    print("%-12s %7s %7s %8s" % ("形态", "事件数", "通过", "通过率"))
    for r in df.group_by("形态").agg(
        pl.len().alias("n"),
        (pl.col("label") == "pass").sum().alias("ok"),
        (pl.col("label") == "no_auditor").sum().alias("na"),
    ).sort("n", descending=True).iter_rows(named=True):
        if r["na"] == r["n"]:
            print("%-12s %7d %7s %8s" % (r["形态"], r["n"], "-", "无审计器"))
        else:
            print("%-12s %7d %7d %7.1f%%" % (r["形态"], r["n"], r["ok"], r["ok"] / r["n"] * 100))

    total = df.height
    passed = (df["label"] == "pass").sum()
    print(f"\n总计: {passed}/{total} 通过 ({passed/total*100:.1f}%)")

    print("\n=== 失败原因 Top 10 ===")
    fail = df.filter(pl.col("label") == "fail")
    if fail.height:
        for r in fail.group_by("fails").agg(pl.len().alias("n")).sort("n", descending=True).head(10).iter_rows(named=True):
            print(f"  {r['n']:6d}  {r['fails'][:80]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT)
    print(f"\n已写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

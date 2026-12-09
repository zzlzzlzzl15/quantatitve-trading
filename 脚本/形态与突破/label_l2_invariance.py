"""L2: 不变性自校验 —— 对变换后的序列**重跑检测器**, 比对结果。

## 核心思想

一个**真正的形态**在以下变换下应仍被检测器识别为同一形态:

| 变换 | 为什么形态应不变 |
|---|---|
| 价格缩放 (×0.5/×2/×10) | 形态是相对几何, 与绝对价位无关 |
| 小幅噪声 (±0.3%) | 真实形态应容忍测量误差 |
| 时间拉伸 (1.5×) | 形状不变, 只是持续更久 |
| 上下翻转 | 底部 ↔ 顶部 (180° 对称性) |

**关键**: 必须**重跑检测器**才能测稳定性。只算几何关系是自欺欺人
(那只会验证自己的数学没写错, 不验证检测器稳不稳)。

## 产出

1. **稳定性分数**: 每个形态在变换下的检出率
2. **脆弱样本**: 加噪声就消失的"形态" → 大概率是噪声
3. **对称性违反**: 翻转后仍判同向 → 破坏了 180° 对称, 必然误报

## 已知局限

检测器基于**枢轴点**, 时间拉伸会改变枢轴点数量与位置,
所以时间拉伸的检出率天然偏低——这是方法特性, 不是 bug。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.pivots import PIVOT_HIGH, PIVOT_LOW, find_pivots  # noqa: E402
from quantlab.patterns.scan import run_detectors  # noqa: E402

EVENTS = ROOT / "external/tick-stock-panel/data/ext_data/ext_sector_pattern_history/part.parquet"
KLINE = ROOT / "data/sector_index/daily.parquet"
OUT = ROOT / "data/pattern_labels_l2.parquet"

SEED = 20261205
NOISE_AMP = 0.003
STRETCH = 1.5

# 形态中文名 → 检测器 key (run_detectors 用的)
CN2KEY = {
    "双底": "double_bottom", "双顶": "double_top",
    "三尊底": "triple_bottom", "三重顶": "triple_top",
    "头肩底": "head_shoulder_bottom", "倒头肩": "inverse_head_shoulders",
    "杯状带柄": "cup_handle",
    "圆弧底": "rounding_bottom", "圆弧顶": "rounding_top",
    "潜伏底": "latent_bottom",
    "V形反转": "v_reversal", "倒V形反转": "inverted_v_reversal",
    "上升三角形": "ascending_triangle", "下降三角形": "descending_triangle",
    "上升楔形": "rising_wedge", "下降楔形": "falling_wedge",
}
# 翻转后应变成的 key (180° 对称)
FLIP_KEY = {
    "double_bottom": "double_top", "double_top": "double_bottom",
    "triple_bottom": "triple_top", "triple_top": "triple_bottom",
    "head_shoulder_bottom": "inverse_head_shoulders",
    "inverse_head_shoulders": "head_shoulder_bottom",
    "rounding_bottom": "rounding_top", "rounding_top": "rounding_bottom",
    "v_reversal": "inverted_v_reversal", "inverted_v_reversal": "v_reversal",
    "ascending_triangle": "descending_triangle",
    "descending_triangle": "ascending_triangle",
    "rising_wedge": "falling_wedge", "falling_wedge": "rising_wedge",
}


def load_lookup() -> dict:
    k = pl.read_parquet(KLINE).rename({"thscode": "symbol"}).sort(["symbol", "date"])
    out = {}
    for sym, g in k.group_by("symbol"):
        s = sym[0] if isinstance(sym, (list, tuple)) else sym
        out[s] = {
            "date": [str(d) for d in g["date"].to_list()],
            "open": g["open"].to_list(), "high": g["high"].to_list(),
            "low": g["low"].to_list(), "close": g["close"].to_list(),
            "volume": g["volume"].to_list(),
        }
    return out


def transform(bars: dict, kind: str, rng: random.Random) -> dict:
    if kind == "scale":
        f = rng.choice([0.5, 2.0, 10.0])
        return {**bars, **{k: [v * f for v in bars[k]]
                          for k in ("open", "high", "low", "close")}}
    if kind == "noise":
        def jit(vals):
            return [v * (1 + rng.uniform(-NOISE_AMP, NOISE_AMP)) for v in vals]
        return {**bars, "open": jit(bars["open"]), "high": jit(bars["high"]),
                "low": jit(bars["low"]), "close": jit(bars["close"])}
    if kind == "flip":
        hi, lo = max(bars["high"]), min(bars["low"])
        m = lambda v: hi + lo - v  # noqa: E731
        return {**bars,
                "open": [m(v) for v in bars["open"]],
                "close": [m(v) for v in bars["close"]],
                "high": [m(v) for v in bars["low"]],
                "low": [m(v) for v in bars["high"]]}
    if kind == "stretch":
        n = len(bars["date"])
        new_n = max(int(n * STRETCH), 8)
        idx = [i * (n - 1) / (new_n - 1) for i in range(new_n)]
        def interp(vals):
            o = []
            for x in idx:
                i0 = int(x)
                i1 = min(i0 + 1, n - 1)
                t = x - i0
                o.append(vals[i0] * (1 - t) + vals[i1] * t)
            return o
        return {"date": [bars["date"][min(int(round(x)), n - 1)] for x in idx],
                **{k: interp(bars[k]) for k in ("open", "high", "low", "close", "volume")}}
    raise ValueError(kind)


def detect(bars: dict, key: str) -> bool:
    """在序列**末端**跑一次检测器, 返回是否命中该形态。"""
    try:
        df = pl.DataFrame({
            "symbol": ["X"] * len(bars["date"]),
            "date": bars["date"],
            "open": bars["open"], "high": bars["high"],
            "low": bars["low"], "close": bars["close"],
            "volume": bars["volume"],
        })
        pv = find_pivots(df, left=3, right=5)
        types = pv["pivot"].to_list()
        plow = [i for i, t in enumerate(types) if t == PIVOT_LOW]
        phigh = [i for i, t in enumerate(types) if t == PIVOT_HIGH]
        hit = run_detectors(key, bars["close"], bars["high"], bars["low"],
                            bars["volume"], plow, phigh)
        return bool(hit and getattr(hit, "found", False))
    except Exception:  # noqa: BLE001 — 检测器对异常输入抛错也算"未命中"
        return False


def main() -> int:
    print("加载 K 线 ...")
    lookup = load_lookup()
    ev = pl.read_parquet(EVENTS)
    sample = ev.sample(n=min(1200, ev.height), seed=SEED)
    rng = random.Random(SEED)
    print(f"抽样 {sample.height} 个事件做变换测试 (每个跑 5 次检测)\n")

    rows = []
    for r in sample.iter_rows(named=True):
        sym = r["板块代码"]
        key = CN2KEY.get(r["形态"])
        kl = lookup.get(sym)
        if key is None or kl is None:
            continue
        pts = json.loads(r["构成点"])
        dates = kl["date"]
        idxs = [dates.index(p["date"]) for p in pts if p["date"] in dates]
        if not idxs:
            continue
        # ⚠️ 窗口必须与原扫描一致 (WINDOW=250), 否则测的是"窗口敏感性"
        #    而不是"召回率" —— 80 根窗口下 V形反转只检出 5.3%, 那个数字
        #    反映的是窗口太窄, 不是检测器差。
        a = max(0, max(idxs) - 249)
        b = max(idxs)
        bars = {k: v[a:b + 1] for k, v in kl.items()}
        if len(bars["date"]) < 200:
            continue

        rec = {"板块代码": sym, "形态": r["形态"], "突破日": str(r["突破日"]),
               "key": key, "len": len(bars["date"])}
        rec["base"] = detect(bars, key)
        for kind in ("scale", "noise", "flip", "stretch"):
            tb = transform(bars, kind, rng)
            if kind == "flip":
                fk = FLIP_KEY.get(key)
                rec[kind] = detect(tb, fk) if fk else None
            else:
                rec[kind] = detect(tb, key)
        rows.append(rec)

    df = pl.DataFrame(rows)
    print("=== L2 不变性自校验 (对变换后序列重跑检测器) ===\n")
    print("%-14s %7s %8s %8s %8s %8s" % ("形态", "样本", "原序列", "缩放", "噪声", "翻转"))
    for pat, g in df.group_by("形态"):
        n = g.height
        if n < 15:
            continue
        base = g["base"].mean() * 100
        sc = g["scale"].mean() * 100
        nz = g["noise"].mean() * 100
        fl = g["flip"].drop_nulls().mean() * 100 if g["flip"].null_count() < n else float("nan")
        print("%-14s %7d %7.1f%% %7.1f%% %7.1f%% %7.1f%%" % (pat, n, base, sc, nz, fl))

    base_all = df["base"].mean() * 100
    print(f"\n整体: 原序列检出 {base_all:.1f}% | 缩放 {df['scale'].mean()*100:.1f}% "
          f"| 噪声 {df['noise'].mean()*100:.1f}% | 翻转 {df['flip'].drop_nulls().mean()*100:.1f}%")

    print("\n=== 判读 ===")
    print(f"  原序列检出率 {base_all:.1f}% —— 这是**检测器在真实数据上的召回基线**")
    sc_rate = df["scale"].mean() * 100
    if sc_rate < base_all - 15:
        print(f"  ❌ 价格缩放后检出率掉到 {sc_rate:.1f}% —— 检测器依赖绝对价位, 违反尺度不变性")
    else:
        print(f"  ✅ 价格缩放稳定 ({sc_rate:.1f}%)")
    nz_rate = df["noise"].mean() * 100
    if nz_rate < base_all - 15:
        print(f"  ❌ 加 ±0.3% 噪声后掉到 {nz_rate:.1f}% —— 检测器在识别噪声, 不是形态")
    else:
        print(f"  ✅ 噪声容忍 ({nz_rate:.1f}%)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT)
    print(f"\n已写出 {OUT} ({df.height} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

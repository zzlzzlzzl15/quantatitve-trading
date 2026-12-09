"""评分卡稳健性检验 —— 量化「白名单」的选择偏误。

## 要回答的问题

评分卡 (`signal_scorecard.py`) 的白名单是从全样本挖出来的: 逐个 (形态×级别)
算 t 值, 取 |t|>2。这个做法有三个已知的隐患:

1. **多重检验**: 16 个组合里挑 3 个买 + 5 个避, 天然会选出 t 大的。
2. **关系翻号**: 逐年 t 值矩阵显示大多数组合符号会变 (见 pattern_t_by_year.py)。
3. **测试期污染**: 白名单含 2024-2026, 而这段占样本 74%。

## 本脚本做什么

### A. 逐组合逐年 t 值矩阵 + 符号稳定性
### B. Bonferroni 多重检验校正 (16 个组合, 族系错误率 5%)
### C. Bootstrap 选择偏误检验 (核心)
   随机从 16 个组合中抽 3 个买 + 5 个避, 重复 2000 次, 看"白名单"规模的
   随机组合能达到多大的 pooled t。实际白名单在分布中的百分位 = 真实超越
   选择偏误的幅度。**这是对"我的白名单是不是只是运气"最直接的检验。**
### D. 逐年 walk-forward 白名单 (挖白名单这个程序本身的样本外价值)
   输出 JSON, 供 e2e_backtest.py 做真正的 walk-forward 回测。

用法:
  .venv/bin/python 脚本/形态与突破/scorecard_robustness.py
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
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

from quantlab.patterns.walkforward_scorecard import load_sector_events_with_ex, t_stat  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "patterns"))
from quantlab.patterns.signal_scorecard import AVOID_SIGNALS, VALID_BUY_SIGNALS  # noqa: E402

N_BOOT = 2000
T_THRESHOLD = 2.0
MIN_N = 50


def pooled_t(df: pl.DataFrame, keys: set, ex_col: str) -> tuple[float, float, int]:
    """keys 可以是 {pattern, scale} 元组集合, 也可以是已经拼好的字符串集合。"""
    if not keys:
        return (0.0, 0.0, 0)
    kset = {k if isinstance(k, str) else f"{k[0]}|{k[1]}" for k in keys}
    sub = df.filter(pl.col("pkey").is_in(kset))
    return t_stat(sub[ex_col])


def main() -> None:
    horizons = [10, 20]
    df = load_sector_events_with_ex(horizons)
    df = df.with_columns(pl.col("breakout_date").dt.year().alias("year"))
    df = df.with_columns(
        (pl.col("pattern") + "|" + pl.col("scale")).alias("pkey"))
    print(f"事件: {df.height} 条, {df['breakout_date'].min()} ~ {df['breakout_date'].max()}")
    years = sorted(df["year"].unique().to_list())

    # ── A. 逐组合逐年 t 值矩阵 ──
    combos = (df.group_by(["direction", "pattern", "scale"], maintain_order=True)
                .agg(pl.len().alias("n_total"))
                .rows())
    combos = [(d, p, s, n) for d, p, s, n in combos]
    print(f"组合数: {len(combos)}\n")

    stats: dict[str, dict] = {}
    for h in horizons:
        col = f"sex_{h}"
        for d, p, s, _ in combos:
            key = f"{p}|{s}"
            sub = df.filter((pl.col("pattern") == p) & (pl.col("scale") == s))
            m, t, n = t_stat(sub[col])
            per_year = {}
            for y in years:
                sy = sub.filter(pl.col("year") == y)
                _, ty, ny = t_stat(sy[col])
                per_year[y] = (ty, ny)
            st = stats.setdefault(key, {"direction": d, "pattern": p, "scale": s})
            st[f"h{h}"] = {"ex": m, "t": t, "n": n, "per_year": per_year}

    for h in horizons:
        print("=" * 100)
        print(f"A. 逐组合逐年 t 值矩阵 —— 市值中性化基准, 持有 {h} 日   (括号内为 n)")
        print("=" * 100)
        hdr = "".join(f"{y:>15}" for y in years)
        print(f"{'形态':<24}{'级别':<8}{'全样本t':>9}{'n':>8}" + hdr + "  符号稳定性")
        stable_cnt = 0
        for d, p, s, _ in combos:
            st = stats[f"{p}|{s}"][f"h{h}"]
            cells, signs = [], []
            for y in years:
                ty, ny = st["per_year"][y]
                if ty is None or ny < 30:
                    cells.append(f"{'n/a':>15}")
                    signs.append(0)
                else:
                    cells.append(f"{ty:>10.2f}({ny:>3})")
                    signs.append(1 if ty > 0 else -1)
            nz = [x for x in signs if x != 0]
            if len(nz) == 0:
                stab = "无"
            elif len(set(nz)) == 1:
                stab = f"✅ 稳定({'正' if nz[0] > 0 else '负'})"
                stable_cnt += 1
            else:
                stab = "❌ 翻号"
            print(f"{p:<24}{s:<8}{st['t']:>9.2f}{st['n']:>8}" + "".join(cells) + f"  {stab}")
        print(f"\n→ 符号稳定的组合: {stable_cnt}/{len(combos)}\n")

    # ── B. Bonferroni 校正 ──
    n_tests = len(combos)
    # Bonferroni: 双侧族系错误率 5%, m 个检验 → 单个检验显著性水平 α/(2m)
    try:
        from scipy import stats as _st  # type: ignore
        bonf_t = float(_st.t.ppf(1 - 0.05 / (2 * n_tests), df=10_000))
    except Exception:
        # 正态近似
        import math
        z = math.sqrt(-2 * math.log(0.05 / (2 * n_tests)))
        bonf_t = z
    print("=" * 100)
    print(f"B. Bonferroni 校正 (族系错误率 5%, {n_tests} 个组合 → 阈值 |t| > {bonf_t:.2f})")
    print("=" * 100)
    for h in horizons:
        sig = [(f"{p}|{s}", stats[f"{p}|{s}"][f"h{h}"]["t"])
               for d, p, s, _ in combos
               if abs(stats[f"{p}|{s}"][f"h{h}"]["t"]) > bonf_t]
        print(f"  {h} 日: 通过校正的组合 {len(sig)} 个 → "
              + ", ".join(f"{k} (t={t:.2f})" for k, t in sig))
    print()

    # ── C. Bootstrap 选择偏误检验 ──
    h = 10
    col = f"sex_{h}"
    buy_keys = set(VALID_BUY_SIGNALS)
    avoid_keys = set(AVOID_SIGNALS)
    actual_buy_ex, actual_buy_t, actual_buy_n = pooled_t(df, buy_keys, col)
    actual_avoid_ex, actual_avoid_t, actual_avoid_n = pooled_t(df, avoid_keys, col)

    bottoms = [f"{p}|{s}" for d, p, s, _ in combos if d == "bottom"]
    tops = [f"{p}|{s}" for d, p, s, _ in combos if d == "top"]
    rng = random.Random(20261204)
    boot_buy_t, boot_avoid_t, boot_spread = [], [], []
    for _ in range(N_BOOT):
        rb = set(rng.sample(bottoms, len(buy_keys)))
        ra = set(rng.sample(tops, len(avoid_keys)))
        _, tb, nb = pooled_t(df, rb, col)
        _, ta, na = pooled_t(df, ra, col)
        if nb >= 30:
            boot_buy_t.append(tb)
        if na >= 30:
            boot_avoid_t.append(ta)
        boot_spread.append(tb - ta)
    boot_buy_t.sort(); boot_avoid_t.sort(); boot_spread.sort()

    def pct(vals: list[float], x: float) -> float:
        if not vals:
            return float("nan")
        lo = sum(1 for v in vals if v < x)
        return 100.0 * lo / len(vals)

    print("=" * 100)
    print(f"C. Bootstrap 选择偏误检验 ({N_BOOT} 次随机抽样)")
    print("   问题: 随机抽 3 个买 + 5 个避, 也能拿到多大的 t? 实际白名单排第几百分位?")
    print("=" * 100)
    print(f"  实际 buy  (n={actual_buy_n}): ex={actual_buy_ex * 100:+.3f}%  t={actual_buy_t:+.2f}"
          f"   → 随机分布百分位 {pct(boot_buy_t, actual_buy_t):.1f}%"
          f"  (随机中位 t={boot_buy_t[len(boot_buy_t) // 2]:+.2f})")
    print(f"  实际 avoid(n={actual_avoid_n}): ex={actual_avoid_ex * 100:+.3f}%  t={actual_avoid_t:+.2f}"
          f"   → 随机分布百分位 {pct(boot_avoid_t, actual_avoid_t):.1f}%"
          f"  (随机中位 t={boot_avoid_t[len(boot_avoid_t) // 2]:+.2f})")
    spread = actual_buy_t - actual_avoid_t
    print(f"  买-避 净 t 差: {spread:+.2f}  → 随机分布百分位 {pct(boot_spread, spread):.1f}%"
          f"  (随机中位 {boot_spread[len(boot_spread) // 2]:+.2f})")
    print()

    # ── D. 逐年 walk-forward 白名单 ──
    print("=" * 100)
    print("D. 逐年 walk-forward 白名单 (白名单只在训练窗内挖)")
    print("=" * 100)
    yearly: dict[str, dict] = {}
    for y in years:
        cutoff = pl.date(y, 1, 1)
        train = df.filter(pl.col("breakout_date") < cutoff)
        test = df.filter((pl.col("breakout_date") >= cutoff)
                        & (pl.col("breakout_date") < pl.date(y + 1, 1, 1)))
        if train.height < 300 or test.height < 50:
            continue
        wb, wa = set(), set()
        for d, p, s, _ in combos:
            sub = train.filter((pl.col("pattern") == p) & (pl.col("scale") == s))
            _, t, n = t_stat(sub[col])
            if n < MIN_N:
                continue
            if d == "bottom" and t >= T_THRESHOLD:
                wb.add(f"{p}|{s}")
            elif d == "top" and t <= -T_THRESHOLD:
                wa.add(f"{p}|{s}")
        _, bt, bn = pooled_t(test, wb, col)
        _, at, an = pooled_t(test, wa, col)
        yearly[str(y)] = {"buy": sorted(wb), "avoid": sorted(wa)}
        print(f"  [{y}] train={train.height:>5} test={test.height:>5} | "
              f"挖出 买{len(wb)} 避{len(wa)} | 测试年 buy t={bt:+.2f} (n={bn})  "
              f"avoid t={at:+.2f} (n={an})")
        for k in sorted(wb):
            print(f"        买 {k}")
        for k in sorted(wa):
            print(f"        避 {k}")

    out_json = ROOT / "reports" / "pattern_events" / "yearly_whitelists.json"
    out_json.write_text(json.dumps(yearly, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n已保存 {out_json}")

    # 汇总表
    rows = []
    for d, p, s, _ in combos:
        st = stats[f"{p}|{s}"]
        r = {"direction": d, "pattern": p, "scale": s,
             "in_white_buy": (p, s) in buy_keys,
             "in_white_avoid": (p, s) in avoid_keys}
        for h in horizons:
            r[f"t{h}"] = st[f"h{h}"]["t"]
            r[f"ex{h}"] = st[f"h{h}"]["ex"]
            r[f"n{h}"] = st[f"h{h}"]["n"]
            ts = [st[f"h{h}"]["per_year"][y][0] for y in years
                  if st[f"h{h}"]["per_year"][y][1] >= 30
                  and st[f"h{h}"]["per_year"][y][0] is not None]
            r[f"sign_stable{h}"] = (len(set(1 if x > 0 else -1 for x in ts)) <= 1
                                    if ts else None)
        rows.append(r)
    tab = ROOT / "reports" / "pattern_events" / "scorecard_robustness.parquet"
    pl.DataFrame(rows).write_parquet(tab)
    print(f"已保存 {tab}")


if __name__ == "__main__":
    main()

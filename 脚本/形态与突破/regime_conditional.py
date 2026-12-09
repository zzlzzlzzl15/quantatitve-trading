"""大盘状态条件化 —— 「底部形态的超额收益是否依赖大盘状态？」

## 要回答的问题

板块层形态突破事件的 10 日超额收益 (ex10) 是否只在某些**大盘状态**下有效?

已知背景 (见 `shape_score.py` / `scorecard_robustness.py` / `walkforward_scorecard.py`):
- 逐 (形态 × 级别) 的 t 值**逐年翻号** (17 个组合只有 1 个符号稳定) → 分类白名单不可靠
- 形态分数 (连续) 稳定预测**未来波动率**, 不预测方向
- 猜测: 底部形态可能只在某些大盘状态下有效

## 本脚本做四件事 (每件都有逐年拆分)

- **A** 状态 × 方向 的逐年超额收益表 (n / mean ex10 / t), 看哪些状态"多数年份为正"
- **B** 状态内部 (形态 × 级别) 组合的逐年 t 值矩阵, 统计每个组合"在多少个状态里符号一致且为正"
- **C** 状态过滤的 **walk-forward** 价值检验 (核心)
      训练窗 (breakout_date < Y-01-01) 内挑 (状态, 方向) → 应用到测试年 Y
      两套基准各跑一遍: `sex_10` (市值中性化) / `eqex_10` (全市场等权)
- **D** 「状态条件化的形态分数」检验: 只在有效状态内算横截面分位 → 逐年 IC 与五分位单调性

## 统计纪律

1. **绝不用测试期数据做选择** —— C 部分的 (状态, 方向) 组合只在训练窗内挑
2. 报 t 值 **和** n; n < 50 的格子显式标注为不可信
3. **符号稳定性** 比单年显著性更重要
4. 不美化结果: 状态过滤不能让关系变稳, 就明确写"不能"
5. 所有特征都是**突破日当时可知**的点时量 (大盘状态是当日收盘后可知的, 形态几何量同理)

用法:
  .venv/bin/python 脚本/形态与突破/regime_conditional.py
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "patterns"))

from quantlab.patterns.walkforward_scorecard import load_sector_events_with_ex  # noqa: E402

OUT_DIR = ROOT / "reports" / "pattern_events"

HORIZON = 10
# 两套基准: sex = 市值中性化 (同规模组等权), eqex = 全市场等权
BENCHMARKS = [("sex_10", "size-neutral 市值中性化"),
              ("eqex_10", "equal-weight 全市场等权")]

# 形态几何特征 (全部是突破日当时可知的点时特征)
SCORE_COLS = ["formed_quality", "volume_ratio", "height_pct", "volume_confirmed"]

STATE_ORDER = ["S1", "S2", "S3", "S4", "S5", "S6a", "S6"]
STATE_LABEL = {
    "S1": "S1 下跌中", "S2": "S2 缩量见底", "S3": "S3 准备反弹",
    "S4": "S4 形态突破", "S5": "S5 趋势中", "S6a": "S6a 顶部预警",
    "S6": "S6 见顶趋势结束",
}

MIN_N_CELL = 50      # n < 50 → 不可信
MIN_N_CELL_B = 30    # B 部分逐年格子 n < 30 → 稀疏
MIN_N_SELECT = 50    # C 部分训练窗选状态的最小 n
T_THRESHOLD = 2.0


# ───────────────────────── 通用工具 ─────────────────────────

def unkey(key):
    """polars v2 的 group_by 迭代键是元组/列表, 统一拆成标量元组。"""
    if isinstance(key, (list, tuple)):
        return tuple(key)
    return (key,)


def fmt_t(t: float) -> str:
    return "  n/a" if t is None or t != t else f"{t:+.2f}"


def spearman(x: pl.Series, y: pl.Series) -> float:
    """无 scipy 依赖的 Spearman 秩相关 (与 shape_score_probe 同口径)。"""
    d = pl.DataFrame({"x": x, "y": y}).drop_nulls()
    if d.height < 30:
        return float("nan")
    rx = d["x"].rank("ordinal").to_numpy()
    ry = d["y"].rank("ordinal").to_numpy()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (rx ** 2).sum() ** 0.5 * (ry ** 2).sum() ** 0.5
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def pooled_t(s: pl.Series) -> tuple[float, float, int]:
    """一组超额收益的 (mean, t, n)。n<5 或方差为 0 时 t 记 0。"""
    s = s.drop_nulls()
    n = len(s)
    if n < 5 or not s.std():
        return (float(s.mean()) if n else 0.0, 0.0, n)
    return (float(s.mean()), float(s.mean() / (s.std() / math.sqrt(n))), n)


def quintile_table(df: pl.DataFrame, score_col: str, ex_col: str,
                   n_q: int = 5) -> list[float | None]:
    """分数五分位 → 各分位平均超额 (从小到大); 样本不足返回 None。"""
    d = df.filter(pl.col(score_col).is_not_null() & pl.col(ex_col).is_not_null())
    if d.height < 100:
        return []
    d = d.with_columns(
        pl.col(score_col).rank("ordinal").over("breakout_date")
        .truediv(pl.len().over("breakout_date"))
        .mul(n_q).ceil().clip(1, n_q).cast(pl.Int32).alias("q"))
    out: list[float | None] = []
    for q in range(1, n_q + 1):
        sub = d.filter(pl.col("q") == q)
        out.append(float(sub[ex_col].mean()) if sub.height >= 20 else None)
    return out


# ───────────────────────── 数据准备 ─────────────────────────

def load_events(horizon: int = HORIZON) -> pl.DataFrame:
    """板块事件 + 两套基准超额收益 + 大盘状态 (按 breakout_date 精确匹配)。"""
    df = load_sector_events_with_ex([horizon])
    reg = pl.read_csv(ROOT / "reports" / "market_regime" / "regime_daily.csv",
                      try_parse_dates=True).select(["date", "state"])
    df = df.join(reg, left_on="breakout_date", right_on="date", how="left")
    n_missing = df.filter(pl.col("state").is_null()).height
    df = df.filter(pl.col("state").is_not_null())
    df = df.with_columns(
        pl.col("state").str.split("_").list.first().alias("state_code"),
        pl.col("breakout_date").dt.year().alias("year"),
        pl.col("volume_confirmed").cast(pl.Float64).fill_null(0.0),
    )
    print(f"事件 {df.height} 条 (状态缺失丢弃 {n_missing} 条), "
          f"{df['breakout_date'].min()} ~ {df['breakout_date'].max()}", flush=True)
    return df


def add_scores(df: pl.DataFrame) -> pl.DataFrame:
    """无条件 composite 分位: 每日内对四个形态几何特征取横截面分位, 再求均值。"""
    out = df
    for c in SCORE_COLS:
        out = out.with_columns(
            (pl.col(c).rank("ordinal").over("breakout_date")
             / pl.len().over("breakout_date")).alias(f"p_{c}"))
    pcols = [f"p_{c}" for c in SCORE_COLS]
    return out.with_columns(
        pl.concat_list(pcols).list.mean().alias("p_composite"))


def add_conditional_scores(df: pl.DataFrame, mask: pl.Expr) -> pl.DataFrame:
    """条件化 composite 分位: **只在 mask 选中的事件子集内**做每日横截面分位。

    mask 必须是一个**点时**条件 (例如 state_code 属于有效状态集合),
    不含任何未来信息 —— 有效状态集合由训练窗决定。
    """
    sub = df.filter(mask)
    for c in SCORE_COLS:
        sub = sub.with_columns(
            (pl.col(c).rank("ordinal").over("breakout_date")
             / pl.len().over("breakout_date")).alias(f"cp_{c}"))
    ccols = [f"cp_{c}" for c in SCORE_COLS]
    return sub.with_columns(
        pl.concat_list(ccols).list.mean().alias("cond_score"))


# ───────────────────────── A: 状态 × 方向 逐年表 ─────────────────────────

def part_a(df: pl.DataFrame, ex_col: str) -> pl.DataFrame:
    rows = []
    for key, sub in df.group_by(["state_code", "direction", "year"],
                                maintain_order=True):
        sc, dr, yr = unkey(key)
        m, t, n = pooled_t(sub[ex_col])
        rows.append({"state_code": sc, "state_label": STATE_LABEL.get(sc, sc),
                     "direction": dr, "year": yr, "n": n,
                     "mean_ex": m, "t": t, "reliable": n >= MIN_N_CELL})
    out = pl.DataFrame(rows).sort(["direction", "state_code", "year"])
    return out


def print_a(a: pl.DataFrame, df: pl.DataFrame, ex_col: str,
             bench_label: str) -> None:
    print("\n" + "=" * 100)
    print(f"A. 状态 × 方向 的逐年超额收益 (ex10, 口径: {bench_label})")
    print("=" * 100)
    for dr in ("bottom", "top"):
        sub = a.filter(pl.col("direction") == dr)
        if sub.height == 0:
            continue
        print(f"\n── 方向: {dr} " + "─" * 80)
        print(f"{'状态':<14}{'年':<7}{'n':>7}{'mean ex%':>11}{'t':>9}   备注")
        for sc in sorted(sub["state_code"].unique().to_list(),
                         key=lambda s: STATE_ORDER.index(s) if s in STATE_ORDER else 99):
            ss = sub.filter(pl.col("state_code") == sc).sort("year")
            for r in ss.iter_rows(named=True):
                note = "" if r["reliable"] else f"⚠ n<{MIN_N_CELL} 不可信"
                print(f"{STATE_LABEL.get(sc, sc):<14}{r['year']:<7}{r['n']:>7}"
                      f"{r['mean_ex'] * 100:>10.3f}%{fmt_t(r['t']):>9}   {note}")
            # 小结
            ts = [x for x in ss["t"].to_list() if x is not None]
            ns = ss["n"].to_list()
            npos = sum(1 for x in ts if x > 0)
            nneg = sum(1 for x in ts if x < 0)
            thin = sum(1 for n in ns if n < MIN_N_CELL)
            ev = df.filter((pl.col("state_code") == sc)
                           & (pl.col("direction") == dr))
            pm, pt, pn = pooled_t(ev[ex_col])
            print(f"{'':<14}{'全样本':<7}{pn:>7}{pm * 100:>10.3f}%"
                  f"{fmt_t(pt):>9}   正 {npos} / 负 {nneg} (共 {len(ts)} 年), "
                  f"逐年同号: {'是' if npos == 0 or nneg == 0 else '否'}"
                  f"{f', 其中 {thin} 年 n<50 不可信' if thin else ''}")


# ───────────────────────── B: 状态内 (形态×级别) 逐年 t 矩阵 ─────────────────────────

def part_b(df: pl.DataFrame, ex_col: str, direction: str) -> pl.DataFrame:
    rows = []
    for key, sub in df.filter(pl.col("direction") == direction).group_by(
            ["state_code", "pattern", "scale", "year"], maintain_order=True):
        sc, pat, scl, yr = unkey(key)
        m, t, n = pooled_t(sub[ex_col])
        rows.append({"state_code": sc, "pattern": pat, "scale": scl,
                     "year": yr, "n": n, "mean_ex": m, "t": t,
                     "reliable": n >= MIN_N_CELL_B})
    return pl.DataFrame(rows)


def summarise_b(b: pl.DataFrame, df: pl.DataFrame, direction: str,
                ex_col: str) -> pl.DataFrame:
    """每个 (pattern, scale) 组合: 在多少个状态里"符号一致且为正"。"""
    rows = []
    combos = b.select(["pattern", "scale"]).unique().sort(["pattern", "scale"])
    for key, sub in b.group_by(["pattern", "scale"], maintain_order=True):
        pat, scl = unkey(key)
        combo = combos.filter((pl.col("pattern") == pat)
                              & (pl.col("scale") == scl))
        n_states_ok = 0
        n_states_consistent = 0
        details = []
        for state, ssub in sub.group_by("state_code", maintain_order=True):
            sc = unkey(state)[0]
            usable = ssub.filter(pl.col("n") >= MIN_N_CELL_B)
            ts = usable["t"].to_list()
            if len(ts) < 3:
                details.append(f"{sc}:样本不足")
                continue
            signs = set(1 if x > 0 else (-1 if x < 0 else 0) for x in ts)
            consistent = len(signs) == 1 and 0 not in signs
            ev = df.filter((pl.col("direction") == direction)
                           & (pl.col("state_code") == sc)
                           & (pl.col("pattern") == pat)
                           & (pl.col("scale") == scl))
            pm, pt, pn = pooled_t(ev[ex_col])
            if consistent:
                n_states_consistent += 1
                if ts[0] > 0:
                    n_states_ok += 1
            details.append(f"{sc}:{'+' if ts[0] > 0 else '-'}"
                           f"{'稳' if consistent else '翻号'}(n={pn})")
        rows.append({"pattern": pat, "scale": scl,
                     "n_states_total": sub["state_code"].n_unique(),
                     "n_states_sign_consistent": n_states_consistent,
                     "n_states_consistent_positive": n_states_ok,
                     "detail": " | ".join(details)})
    return pl.DataFrame(rows)


def print_b(b: pl.DataFrame, summ: pl.DataFrame, direction: str,
            bench_label: str) -> None:
    print("\n" + "=" * 100)
    print(f"B. 状态内部 (形态 × 级别) 的逐年 t 值矩阵 —— 方向 {direction} "
          f"(ex10, 口径: {bench_label})")
    print("=" * 100)
    for sc in sorted(b["state_code"].unique().to_list(),
                     key=lambda s: STATE_ORDER.index(s) if s in STATE_ORDER else 99):
        sub = b.filter(pl.col("state_code") == sc)
        combos = sub.select(["pattern", "scale"]).unique().sort(
            ["pattern", "scale"])
        years = sorted(sub["year"].unique().to_list())
        print(f"\n── 状态 {STATE_LABEL.get(sc, sc)}  "
              + "─" * (60 - len(STATE_LABEL.get(sc, sc))))
        hdr = f"{'形态|级别':<28}" + "".join(f"{y:>10}" for y in years)
        print(hdr)
        for crow in combos.iter_rows(named=True):
            cells = []
            for y in years:
                r = sub.filter((pl.col("pattern") == crow["pattern"])
                               & (pl.col("scale") == crow["scale"])
                               & (pl.col("year") == y))
                if r.height == 0:
                    cells.append(f"{'-':>10}")
                    continue
                r = r.row(0, named=True)
                mark = "" if r["n"] >= MIN_N_CELL_B else "*"
                cells.append(f"{fmt_t(r['t'])}{mark}({r['n']})".rjust(10))
            print(f"{crow['pattern'] + '|' + crow['scale']:<28}" + "".join(cells))
        print("  (* = 该年 n<%d, 样本稀疏不可信)" % MIN_N_CELL_B)

    print(f"\n  每个 (形态|级别) 组合在多少个状态里「符号一致且为正」:")
    print(f"  {'形态|级别':<28}{'状态数':>7}{'符号一致':>10}{'一致且为正':>12}")
    for r in summ.sort(["n_states_consistent_positive", "pattern", "scale"],
                       descending=[True, False, False]).iter_rows(named=True):
        print(f"{r['pattern'] + '|' + r['scale']:<28}"
              f"{r['n_states_total']:>7}{r['n_states_sign_consistent']:>10}"
              f"{r['n_states_consistent_positive']:>12}")


# ───────────────────────── C: 状态过滤的 walk-forward ─────────────────────────

def select_states(train: pl.DataFrame, direction: str, ex_col: str,
                  rule: str, t_thr: float, min_n: int) -> tuple[list[str], dict]:
    """**只用训练窗**挑出有效的 (状态) 集合, 并返回训练窗统计。"""
    stats = {}
    for key, sub in train.filter(pl.col("direction") == direction).group_by(
            "state_code", maintain_order=True):
        sc = unkey(key)[0]
        m, t, n = pooled_t(sub[ex_col])
        stats[sc] = {"mean": m, "t": t, "n": n}
    selected = []
    for sc, st in stats.items():
        if st["n"] < min_n:
            continue
        if rule == "abs":
            ok = abs(st["t"]) >= t_thr
        elif rule == "signed":
            # 方向一致性: bottom 期望 ex 为正, top 期望 ex 为负
            ok = (st["t"] >= t_thr) if direction == "bottom" else (st["t"] <= -t_thr)
        else:
            raise ValueError(rule)
        if ok:
            selected.append(sc)
    return selected, stats


def part_c(df: pl.DataFrame, ex_col: str, direction: str, rule: str,
           test_years: list[int], t_thr: float, min_n: int) -> tuple[pl.DataFrame,
                                                                    pl.DataFrame]:
    """walk-forward: 训练窗选状态 → 应用到测试年。返回 (逐折明细, 汇总)。"""
    fold_rows, pooled_parts = [], []
    for y in test_years:
        cutoff = pl.date(y, 1, 1)
        train = df.filter(pl.col("breakout_date") < cutoff)
        test = df.filter((pl.col("breakout_date") >= cutoff)
                         & (pl.col("breakout_date") < pl.date(y + 1, 1, 1)))
        train_d = train.filter(pl.col("direction") == direction)
        test_d = test.filter(pl.col("direction") == direction)
        if train_d.height < 200 or test_d.height < 50:
            print(f"  [{y}] 样本不足, 跳过 (train={train_d.height}, "
                  f"test={test_d.height})")
            continue
        selected, stats = select_states(train, direction, ex_col, rule,
                                        t_thr, min_n)
        mask = (pl.col("state_code").is_in(selected) if selected
                else pl.lit(False))
        f_ex, f_t, f_n = pooled_t(test_d.filter(mask)[ex_col])
        b_ex, b_t, b_n = pooled_t(test_d[ex_col])
        pooled_parts.append(test_d.filter(mask).select(
            ["breakout_date", "state_code", ex_col]))
        fold_rows.append({
            "test_year": y, "direction": direction, "rule": rule,
            "benchmark": ex_col, "selected_states": ";".join(sorted(selected)),
            "n_train": train_d.height, "n_test": test_d.height,
            "filtered_n": f_n, "filtered_mean_ex": f_ex, "filtered_t": f_t,
            "base_n": b_n, "base_mean_ex": b_ex, "base_t": b_t,
            "train_state_stats": ";".join(
                f"{sc}:n={s['n']},t={s['t']:+.2f}"
                for sc, s in sorted(stats.items())),
        })
    if not fold_rows:
        return pl.DataFrame(), pl.DataFrame()

    # pooled: 把各折"被选中状态"下的事件合起来
    allp = pl.concat(pooled_parts)
    p_ex, p_t, p_n = pooled_t(allp[ex_col])
    base_all = df.filter(pl.col("direction") == direction)
    base_all = pl.concat([
        base_all.filter((pl.col("breakout_date") >= pl.date(y, 1, 1))
                        & (pl.col("breakout_date") < pl.date(y + 1, 1, 1)))
        for y in [r["test_year"] for r in fold_rows]])
    b_ex, b_t, b_n = pooled_t(base_all[ex_col])
    ts = [r["filtered_t"] for r in fold_rows]
    bts = [r["base_t"] for r in fold_rows]
    npos = sum(1 for x in ts if x > 0)
    nneg = sum(1 for x in ts if x < 0)
    bpos = sum(1 for x in bts if x > 0)
    bneg = sum(1 for x in bts if x < 0)
    summary = pl.DataFrame([{
        "test_year": "POOLED", "direction": direction, "rule": rule,
        "benchmark": ex_col,
        "selected_states": ";".join(sorted({
            s for r in fold_rows for s in r["selected_states"].split(";") if s})),
        "n_train": sum(r["n_train"] for r in fold_rows),
        "n_test": sum(r["n_test"] for r in fold_rows),
        "filtered_n": p_n, "filtered_mean_ex": p_ex, "filtered_t": p_t,
        "base_n": b_n, "base_mean_ex": b_ex, "base_t": b_t,
        "train_state_stats": "",
    }])
    summary = summary.with_columns(
        pl.lit(f"{npos}正/{nneg}负").alias("filtered_yearly_sign"),
        pl.lit(f"{bpos}正/{bneg}负").alias("base_yearly_sign"),
        pl.lit(",".join(fmt_t(x) for x in ts)).alias("filtered_yearly_t"),
        pl.lit(",".join(fmt_t(x) for x in bts)).alias("base_yearly_t"),
    )
    return pl.DataFrame(fold_rows), summary


def print_c(folds: pl.DataFrame, summary: pl.DataFrame, ex_col: str,
            bench_label: str, direction: str, rule: str) -> None:
    print("\n" + "=" * 100)
    print(f"C. 状态过滤的 walk-forward 检验 —— 方向 {direction} / 选择规则 {rule} "
          f"(ex10, 口径: {bench_label})")
    print("=" * 100)
    print("  训练窗 = breakout_date < 测试年 01-01; 选择只在训练窗内做")
    for r in folds.iter_rows(named=True):
        print(f"\n  ── 测试年 {r['test_year']}  (train n={r['n_train']}, "
              f"test n={r['n_test']})")
        print(f"     训练窗选中状态: {r['selected_states'] or '(无)'}")
        print(f"     训练窗统计: {r['train_state_stats']}")
        print(f"     过滤后: ex={r['filtered_mean_ex'] * 100:+.3f}% "
              f"t={fmt_t(r['filtered_t'])} n={r['filtered_n']}"
              f"{'  ⚠n<50' if r['filtered_n'] < MIN_N_CELL else ''}")
        print(f"     不过滤: ex={r['base_mean_ex'] * 100:+.3f}% "
              f"t={fmt_t(r['base_t'])} n={r['base_n']}")
    if summary.height:
        s = summary.row(0, named=True)
        print(f"\n  ── 汇总 (各测试年合并)")
        print(f"     过滤后 pooled: ex={s['filtered_mean_ex'] * 100:+.3f}% "
              f"t={fmt_t(s['filtered_t'])} n={s['filtered_n']}   "
              f"逐年 t: {s['filtered_yearly_t']}  同号: {s['filtered_yearly_sign']}")
        print(f"     不过滤 pooled: ex={s['base_mean_ex'] * 100:+.3f}% "
              f"t={fmt_t(s['base_t'])} n={s['base_n']}   "
              f"逐年 t: {s['base_yearly_t']}  同号: {s['base_yearly_sign']}")


# ───────────────────────── D: 状态条件化的形态分数 ─────────────────────────

def ic_within_day(df: pl.DataFrame, score_col: str, ex_col: str) -> float:
    """日内 IC: 每个交易日内各算一次 Spearman, 再按日样本量加权平均。

    比"全年 pooled 秩相关"更严格 —— 要求**同一天内**高分形态的收益更高。
    """
    d = df.filter(pl.col(score_col).is_not_null() & pl.col(ex_col).is_not_null())
    if d.height < 60:
        return float("nan")
    num = den = 0.0
    for _, sub in d.group_by("breakout_date"):
        v = spearman(sub[score_col], sub[ex_col])
        if v == v:
            num += v * sub.height
            den += sub.height
    return num / den if den > 0 else float("nan")


def part_d(df: pl.DataFrame, ex_col: str, direction: str,
           scenarios: dict[str, dict[int, list[str]]],
           all_years: list[int]) -> pl.DataFrame:
    """有效状态内算横截面分位 → 逐年 IC 与五分位单调性; 与无条件分数对比。

    ⚠ 重要口径说明: 大盘状态是**日级**变量 (同一天所有板块共享同一个状态),
    所以"只在有效状态内计算横截面分位"并不会改变任何一天的日内排序 ——
    条件化分数与无条件分数在数值上完全相同 (脚本内会验证这一点)。
    因此 D 部分真正能检验的是: **把样本限制在有效状态的交易日上**,
    分数的方向预测力是否变好。
    """
    rows = []
    for scen, state_by_year in scenarios.items():
        for y in all_years:
            vstates = state_by_year.get(y)
            if vstates is None:
                continue
            year_df = df.filter((pl.col("year") == y)
                                & (pl.col("direction") == direction))
            if year_df.height < 100:
                continue
            mask = pl.col("state_code").is_in(vstates)
            # 无条件: 同年同方向全样本的每日横截面分位
            uncond = year_df
            for c in SCORE_COLS:
                uncond = uncond.with_columns(
                    (pl.col(c).rank("ordinal").over("breakout_date")
                     / pl.len().over("breakout_date")).alias(f"up_{c}"))
            ucols = [f"up_{c}" for c in SCORE_COLS]
            uncond = uncond.with_columns(
                pl.concat_list(ucols).list.mean().alias("uncond_score"))
            # 条件化: 只在有效状态子集内做每日横截面分位
            cond = add_conditional_scores(uncond, mask)
            if cond.height < 60:
                continue
            # 验证: 条件化分数是否与无条件分数数值相同 (日级状态 ⇒ 应当相同)
            maxdiff = float((cond["cond_score"] - cond["uncond_score"]).abs().max())
            for label, sub, scol in (
                    ("条件化分数(仅有效状态)", cond, "cond_score"),
                    ("无条件分数(同年同方向全样本)", uncond, "uncond_score")):
                ic = spearman(sub[scol], sub[ex_col])
                wic = ic_within_day(sub, scol, ex_col)
                qs = quintile_table(sub, scol, ex_col)
                rows.append({"scenario": scen, "year": y,
                             "direction": direction, "benchmark": ex_col,
                             "score": label, "n": sub.height,
                             "ic_global": ic, "ic_within_day": wic,
                             "q1": qs[0] if len(qs) > 0 else None,
                             "q2": qs[1] if len(qs) > 1 else None,
                             "q3": qs[2] if len(qs) > 2 else None,
                             "q4": qs[3] if len(qs) > 3 else None,
                             "q5": qs[4] if len(qs) > 4 else None,
                             "q5_minus_q1": (qs[4] - qs[0])
                             if len(qs) == 5 and qs[0] is not None
                             and qs[4] is not None else None,
                             "valid_states": ";".join(vstates),
                             "max_abs_score_diff": maxdiff})
    return pl.DataFrame(rows)


def print_d(d: pl.DataFrame, ex_col: str, bench_label: str,
            direction: str) -> None:
    print("\n" + "=" * 100)
    print(f"D. 状态条件化的形态分数 —— 逐年 IC 与五分位单调性 "
          f"(方向 {direction}, ex10, 口径: {bench_label})")
    print("=" * 100)
    print("  注: 大盘状态是**日级**变量 (同一天所有板块共享同一状态),")
    print("      所以'只在有效状态内算横截面分位'不改变日内排序 →")
    print("      条件化分数与无条件分数数值相同 (见 max|Δ| 列),")
    print("      D 部分真正检验的是'把样本限制在有效状态的交易日上'。")
    for scen in d["scenario"].unique().sort().to_list():
        s0 = d.filter(pl.col("scenario") == scen)
        print(f"\n  ── 场景: {scen}")
        for score in s0["score"].unique().sort().to_list():
            sub = s0.filter(pl.col("score") == score).sort("year")
            if sub.height == 0:
                continue
            print(f"     · {score}")
            print(f"       {'年':<7}{'n':>7}{'全局IC':>9}{'日内IC':>9}   "
                  + "".join(f"{'Q'+str(i+1):>10}" for i in range(5))
                  + f"{'Q5-Q1':>11}")
            ics = []
            for r in sub.iter_rows(named=True):
                icv = r["ic_global"]
                wv = r["ic_within_day"]
                if icv is not None and icv == icv:
                    ics.append(icv)
                qs = ""
                for i in range(1, 6):
                    v = r["q" + str(i)]
                    qs += (f"{v * 100:>9.2f}%" if v is not None else f"{'n/a':>10}")
                sp = (f"{r['q5_minus_q1'] * 100:>10.2f}%"
                      if r["q5_minus_q1"] is not None else f"{'n/a':>11}")
                ics_s = f"{icv:>9.3f}" if icv is not None and icv == icv else "      n/a"
                wics_s = f"{wv:>9.3f}" if wv is not None and wv == wv else "      n/a"
                print(f"       {r['year']:<7}{r['n']:>7}{ics_s}{wics_s}   {qs}{sp}")
            signs = [1 if x > 0 else -1 for x in ics]
            same = len(set(signs)) <= 1 if signs else False
            npos = sum(1 for s in signs if s > 0)
            nneg = len(signs) - npos
            if same and signs and signs[0] > 0:
                lab = "✅ 同号(全正)"
            elif same and signs:
                lab = "✅ 同号(全负)"
            else:
                lab = "❌ 翻号"
            print(f"       → 全局IC 同号年数: {npos}正/{nneg}负 (共 {len(ics)} 年) "
                  f"{lab}")




# ───────────────────────── 主流程 ─────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-years", default="2024,2025,2026")
    ap.add_argument("--t-threshold", type=float, default=T_THRESHOLD)
    ap.add_argument("--min-n", type=int, default=MIN_N_SELECT)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    args = ap.parse_args()
    test_years = [int(x) for x in args.test_years.split(",")]

    print("加载板块事件 + 两套基准超额收益 + 大盘状态 ...", flush=True)
    df = load_events(args.horizon)
    df = add_scores(df)
    all_years = sorted(df["year"].unique().to_list())
    print(f"可检验年份: {all_years}")

    a_all, b_all, c_folds, c_summ, d_all = [], [], [], [], []
    for ex_col, bench_label in BENCHMARKS:
        print("\n" + "#" * 100)
        print(f"### 基准口径: {ex_col} —— {bench_label}")
        print("#" * 100)

        # ── A ──
        a = part_a(df, ex_col)
        a_all.append(a.with_columns(pl.lit(ex_col).alias("benchmark")))
        print_a(a, df, ex_col, bench_label)

        # ── B ──
        for direction in ("bottom", "top"):
            b = part_b(df, ex_col, direction)
            summ = summarise_b(b, df, direction, ex_col)
            b_all.append(b.with_columns(
                pl.lit(direction).alias("direction"),
                pl.lit(ex_col).alias("benchmark")))
            print_b(b, summ, direction, bench_label)

        # ── C ──
        for direction in ("bottom", "top"):
            for rule in ("abs", "signed"):
                folds, summ = part_c(df, ex_col, direction, rule, test_years,
                                     args.t_threshold, args.min_n)
                if folds.height == 0:
                    continue
                c_folds.append(folds)
                c_summ.append(summ)
                print_c(folds, summ, ex_col, bench_label, direction, rule)

        # ── D ──
        # 场景 1: walk-forward 有效状态 (每个测试年用各自的训练窗选出)
        # 场景 2: S3 固定 (A 部分看到的唯一逐年同号状态; 全样本描述, 含选择偏误)
        # 场景 3: 全部状态 (无条件对照)
        for direction in ("bottom",):
            wf_by_year = {}
            for y in test_years:
                cutoff = pl.date(y, 1, 1)
                train = df.filter(pl.col("breakout_date") < cutoff)
                sel, _ = select_states(train, direction, ex_col, "signed",
                                       args.t_threshold, args.min_n)
                wf_by_year[y] = sel
            s3_by_year = {y: ["S3"] for y in all_years}
            all_by_year = {y: sorted(df["state_code"].unique().to_list())
                           for y in all_years}
            scenarios = {
                "walk-forward 有效状态 (无选择偏误)": wf_by_year,
                "S3 固定 (A 部分结论, 全样本描述, 含选择偏误)": s3_by_year,
                "全部状态 (无条件对照)": all_by_year,
            }
            d = part_d(df, ex_col, direction, scenarios, all_years)
            if d.height:
                d_all.append(d)
                print_d(d, ex_col, bench_label, direction)

    # ── 落盘 ──
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a_df = pl.concat(a_all, how="vertical_relaxed")
    b_df = pl.concat(b_all, how="vertical_relaxed")
    c_df = pl.concat(c_folds, how="vertical_relaxed")
    cs_df = pl.concat(c_summ, how="vertical_relaxed")
    d_df = pl.concat(d_all, how="vertical_relaxed") if d_all else pl.DataFrame()

    a_df.write_parquet(OUT_DIR / "regime_conditional_a.parquet")
    b_df.write_parquet(OUT_DIR / "regime_conditional_b.parquet")
    c_df.write_parquet(OUT_DIR / "regime_conditional_c.parquet")
    cs_df.write_parquet(OUT_DIR / "regime_conditional_c_summary.parquet")
    d_df.write_parquet(OUT_DIR / "regime_conditional_d.parquet")

    parts = []
    for name, frame in (("A", a_df), ("B", b_df), ("C", c_df),
                        ("C_summary", cs_df), ("D", d_df)):
        if frame.height == 0:
            continue
        parts.append(frame.with_columns(pl.lit(name).alias("part")))
    main_df = pl.concat(parts, how="diagonal_relaxed")
    main_df.write_parquet(OUT_DIR / "regime_conditional.parquet")
    print(f"\n已保存:\n  {OUT_DIR / 'regime_conditional.parquet'}\n"
          f"  {OUT_DIR / 'regime_conditional_a.parquet'}\n"
          f"  {OUT_DIR / 'regime_conditional_b.parquet'}\n"
          f"  {OUT_DIR / 'regime_conditional_c.parquet'}\n"
          f"  {OUT_DIR / 'regime_conditional_c_summary.parquet'}\n"
          f"  {OUT_DIR / 'regime_conditional_d.parquet'}")


if __name__ == "__main__":
    main()

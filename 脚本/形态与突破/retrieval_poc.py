"""形态检索层 POC —— 「相似片段的条件收益」能不能替代「静态白名单」。

> 动机: 静态 (形态 × 级别) 白名单逐年翻号 (docs/SHAPE_SCORE_POSITION_SIZING.md §2),
> LightGBM 样本外 IC ≈ 0 (docs/ML_SHAPE_EXPERIMENT.md)。本 POC 检验第三条路:
> **点时 kNN 条件均值** —— 找到历史上「形态 + 上下文」都相似的、且标签已经走完的样本,
> 用它们的平均超额做条件估计。

## 检验协议 (与本仓库其它实验一致)

- 标签: `ex_10` = 突破日 T 收盘确认 → T+1 开盘买入 → 持有 10 日的收益,
  减**同日全市场等权板块**平均, 含双边成本 0.31%。
- 邻域点时约束: 邻居的标签必须在查询日之前**已经走完** (ready_date <= query_date)。
- **超参在测试年之前选**: mode / k / ctx_weight / shrink 只用训练窗的数据挑,
  测试年从未参与挑选 —— 否则又是一次选择偏误。
- **随机零假设**: 同一折内用打乱分数做完全相同的选股, 重复 200 次。
- 逐年 t 值与符号稳定性 —— 本仓库的硬标准 (|t| > 2 且逐年同号才算数)。

## 判据

| 结论 | 条件 |
|---|---|
| ✅ 检索层可用 | 合并 OOS IC ≥ 0.03 且 top-20 超额 t > 2 且优于随机零假设 |
| ⚠️ 只对波动率有用 | 方向上无效, 但分数与未来波动率 IC 逐年同号 |
| ❌ 检索层无效 | OOS IC ≈ 0 且 top-20 不优于随机 |

用法:
    .venv/bin/python 脚本/形态与突破/retrieval_poc.py
    .venv/bin/python 脚本/形态与突破/retrieval_poc.py --horizon 10 --k-grid 20,50,100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.retrieval import (  # noqa: E402
    apply_shrink,
    build_event_panel,
    knn_conditionals,
    retrieval_scores,
)

OUT_DIR = ROOT / "reports" / "pattern_events"
N_RANDOM = 200


# ──────────────────────────────────────────────────────────────────────────
# 统计工具
# ──────────────────────────────────────────────────────────────────────────

def t_stat(a: np.ndarray) -> tuple[float, float]:
    a = a[np.isfinite(a)]
    if a.size < 5 or a.std() == 0:
        return (float(a.mean()) if a.size else 0.0, 0.0)
    return float(a.mean()), float(a.mean() / (a.std() / np.sqrt(a.size)))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return 0.0
    ra = _rank(a[m])
    rb = _rank(b[m])
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(x.size, dtype=np.float64)
    # 处理并列: 取平均秩
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def quantile_spread(score: np.ndarray, ex: np.ndarray, q: int = 5) -> tuple[float, float]:
    """按分数分 q 档, 返回 (最高档均值 - 最低档均值, 该价差的 t 值)。"""
    m = np.isfinite(score) & np.isfinite(ex)
    s, e = score[m], ex[m]
    if s.size < q * 3:
        return 0.0, 0.0
    ranks = _rank(s)
    edges = np.quantile(ranks, np.linspace(0, 1, q + 1))
    top = e[ranks >= edges[-2]]
    bot = e[ranks <= edges[1]]
    if top.size < 5 or bot.size < 5:
        return 0.0, 0.0
    diff = top - bot
    return float(diff.mean()), t_stat(diff)[1]


def top_k_ex(score: np.ndarray, ex: np.ndarray, k: int = 20) -> tuple[float, float, int]:
    """全局取分数最高的 k 个, 返回 (平均超额, t, n)。"""
    m = np.isfinite(score) & np.isfinite(ex)
    s, e = score[m], ex[m]
    if s.size == 0:
        return 0.0, 0.0, 0
    idx = np.argsort(s, kind="stable")[::-1][:k]
    sel = e[idx]
    return float(sel.mean()), t_stat(sel)[1], int(sel.size)


def daily_top_k_ex(score: np.ndarray, ex: np.ndarray, day: np.ndarray, k: int = 20) -> tuple[float, float, int]:
    """每天取分数最高的 k 个 (更接近实盘), 返回 (平均超额, t, 事件数)。"""
    m = np.isfinite(score) & np.isfinite(ex)
    s, e, d = score[m], ex[m], day[m]
    if s.size == 0:
        return 0.0, 0.0, 0
    out = []
    for day_v in np.unique(d):
        sel = np.flatnonzero(d == day_v)
        if sel.size == 0:
            continue
        take = sel[np.argsort(s[sel], kind="stable")[::-1][:k]]
        out.append(e[take])
    if not out:
        return 0.0, 0.0, 0
    flat = np.concatenate(out)
    return float(flat.mean()), t_stat(flat)[1], int(flat.size)


def random_baseline(score: np.ndarray, ex: np.ndarray, day: np.ndarray,
                     k: int = 20, n_rounds: int = N_RANDOM, seed: int = 42) -> dict:
    """随机分数零假设: 同一折内用打乱分数做完全相同的选股。"""
    rng = np.random.default_rng(seed)
    m = np.isfinite(score) & np.isfinite(ex)
    s, e, d = score[m], ex[m], day[m]
    tops, spreads = [], []
    for _ in range(n_rounds):
        perm = rng.permutation(s.size)
        ex_p, _, _ = daily_top_k_ex(s[perm], e, d, k)
        tops.append(ex_p)
        sp, _ = quantile_spread(s[perm], e)
        spreads.append(sp)
    obs_top, obs_t, _ = daily_top_k_ex(s, e, d, k)
    obs_sp, obs_sp_t = quantile_spread(s, e)
    return {
        "obs_top": obs_top, "obs_top_t": obs_t,
        "null_top_mean": float(np.mean(tops)), "null_top_std": float(np.std(tops)),
        "p_top": float(np.mean(np.array(tops) >= obs_top)),
        "obs_spread": obs_sp, "obs_spread_t": obs_sp_t,
        "null_spread_mean": float(np.mean(spreads)), "null_spread_std": float(np.std(spreads)),
        "p_spread": float(np.mean(np.array(spreads) >= obs_sp)),
    }


# ──────────────────────────────────────────────────────────────────────────
# 超参网格 (只用训练窗挑选)
# ──────────────────────────────────────────────────────────────────────────

MODES = ("bucket", "global", "regime")
K_GRID = (20, 50, 100)
CTX_GRID = (0.0, 0.5, 1.0)
SHRINK_GRID = (5.0, 20.0, 50.0)


def _panel_with_scores(panel: pl.DataFrame, mode: str, k: int,
                       ctx_weight: float, shrink: float, label_col: str) -> pl.DataFrame:
    return retrieval_scores(panel, mode=mode, k=k, ctx_weight=ctx_weight,
                            shrink=shrink, label_col=label_col)


def select_hyperparams(panel: pl.DataFrame, train_end_year: int,
                       label_col: str = "ex") -> dict:
    """只用训练窗 (breakout_date 年份 <= train_end_year) 选超参。

    目标函数 = 训练窗内的 IC (Spearman) —— 与最终要评估的指标同族,
    但**不**用 top-20 超额, 避免在稀疏的 top 档上选参过拟合。

    成本控制: kNN 只依赖 (mode, k, ctx_weight), 收缩只是后处理 ⇒ 网格里
    27 次 kNN (3×3×3), shrink 的 3 个取值复用同一批 kNN 结果。
    """
    years = panel["breakout_date"].dt.year().to_numpy()
    train_mask = years <= train_end_year
    best = None
    for mode in MODES:
        for k in K_GRID:
            for ctx in CTX_GRID:
                try:
                    stats = knn_conditionals(panel, mode=mode, k=k, ctx_weight=ctx,
                                             label_col=label_col)
                except Exception:  # noqa: BLE001 — 网格里某个组合失败不该中断整个 POC
                    continue
                for shrink in SHRINK_GRID:
                    score = apply_shrink(stats, shrink)
                    ic = spearman(score[train_mask],
                                  panel[label_col].to_numpy()[train_mask])
                    if not np.isfinite(ic):
                        continue
                    if best is None or ic > best["train_ic"]:
                        best = {"mode": mode, "k": k, "ctx_weight": ctx,
                                "shrink": shrink, "train_ic": float(ic)}
    return best or {"mode": "bucket", "k": 50, "ctx_weight": 1.0, "shrink": 20.0, "train_ic": 0.0}


# ──────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--folds", default="2024:2023,2025:2024,2026:2025",
                    help="测试年:训练截止年")
    ap.add_argument("--label", default="ex")
    ap.add_argument("--out", default=str(OUT_DIR / "retrieval_poc.parquet"))
    args = ap.parse_args()

    print(f"构建事件面板 (H={args.horizon}) ...")
    panel = build_event_panel(horizon=args.horizon)
    print(f"  事件 {panel.height} 条 / {panel['symbol'].n_unique()} 个板块 "
          f"/ {panel['breakout_date'].min()} ~ {panel['breakout_date'].max()}")

    # ── 第一部分: 默认超参下, 检索分数与超额的关系 (无选参, 纯诊断) ──
    print("\n" + "=" * 78)
    print("一、检索分数 vs 超额 (默认超参 bucket/k=50/ctx=1/shrink=20, 未做任何选参)")
    print("=" * 78)
    base = retrieval_scores(panel, mode="bucket", k=50, ctx_weight=1.0, shrink=20.0,
                            label_col=args.label)
    for direction in ("bottom", "top"):
        sub = base.filter(pl.col("direction") == direction)
        s = sub["ret_score"].to_numpy()
        e = sub[args.label].to_numpy()
        ic = spearman(s, e)
        sp, sp_t = quantile_spread(s, e)
        top, top_t, n = top_k_ex(s, e)
        print(f"\n[{direction}] n={sub.height}")
        print(f"  Spearman IC        = {ic:+.4f}")
        print(f"  Q5-Q1 超额价差     = {sp:+.3%}  (t={sp_t:+.2f})")
        print(f"  全局 top-20 超额   = {top:+.3%}  (t={top_t:+.2f}, n={n})")
        # 逐年 IC —— 本仓库的硬标准: 符号必须逐年稳定
        print("  逐年 IC / Q5-Q1:")
        for year in sorted(set(sub["breakout_date"].dt.year().to_list())):
            ys = sub.filter(pl.col("breakout_date").dt.year() == year)
            ic_y = spearman(ys["ret_score"].to_numpy(), ys[args.label].to_numpy())
            sp_y, sp_yt = quantile_spread(ys["ret_score"].to_numpy(), ys[args.label].to_numpy())
            print(f"    {year}: IC={ic_y:+.4f}  Q5-Q1={sp_y:+.3%} (t={sp_yt:+.2f})  n={ys.height}")

    # ── 第二部分: walk-forward 超参选择 + 样本外评估 ──
    print("\n" + "=" * 78)
    print("二、Walk-forward: 超参只用测试年之前的数据选")
    print("=" * 78)
    rows = []
    for spec in args.folds.split(","):
        test_year, train_end = (int(x) for x in spec.split(":"))
        hp = select_hyperparams(panel, train_end, args.label)
        print(f"\n[折] 测试年 {test_year} (训练窗 ≤ {train_end})")
        print(f"  选中超参: {hp}")
        scored = _panel_with_scores(panel, hp["mode"], hp["k"], hp["ctx_weight"],
                                    hp["shrink"], args.label)
        test = scored.filter(pl.col("breakout_date").dt.year() == test_year)
        s = test["ret_score"].to_numpy()
        e = test[args.label].to_numpy()
        d = test["breakout_date"].to_numpy()
        ic = spearman(s, e)
        sp, sp_t = quantile_spread(s, e)
        top, top_t, n = top_k_ex(s, e)
        dtop, dtop_t, dn = daily_top_k_ex(s, e, d)
        rb = random_baseline(s, e, d)
        print(f"  样本外 IC            = {ic:+.4f}")
        print(f"  样本外 Q5-Q1         = {sp:+.3%} (t={sp_t:+.2f})")
        print(f"  样本外 全局 top-20   = {top:+.3%} (t={top_t:+.2f}, n={n})")
        print(f"  样本外 日频 top-20   = {dtop:+.3%} (t={dtop_t:+.2f}, n={dn})")
        print(f"  日频 top-20 随机零假设 = {rb['null_top_mean']:+.3%} ± {rb['null_top_std']:.3%} "
              f"(p={rb['p_top']:.3f})")
        rows.append({
            "test_year": test_year, "train_end": train_end,
            **{k: hp[k] for k in ("mode", "k", "ctx_weight", "shrink")},
            "train_ic": hp["train_ic"], "oos_ic": ic,
            "oos_spread": sp, "oos_spread_t": sp_t,
            "oos_top20": top, "oos_top20_t": top_t,
            "oos_daily_top20": dtop, "oos_daily_top20_t": dtop_t,
            "null_daily_top20": rb["null_top_mean"], "p_daily_top20": rb["p_top"],
            "null_spread": rb["null_spread_mean"], "p_spread": rb["p_spread"],
            "n": test.height,
        })

    res = pl.DataFrame(rows)
    print("\n" + "=" * 78)
    print("三、合并 OOS 汇总")
    print("=" * 78)
    print(res.select(["test_year", "mode", "k", "ctx_weight", "shrink",
                      "oos_ic", "oos_spread", "oos_spread_t",
                      "oos_daily_top20", "oos_daily_top20_t", "p_daily_top20"]))

    # 合并 OOS 的合并指标
    oos_parts = []
    for spec in args.folds.split(","):
        test_year, train_end = (int(x) for x in spec.split(":"))
        hp = select_hyperparams(panel, train_end, args.label)
        scored = _panel_with_scores(panel, hp["mode"], hp["k"], hp["ctx_weight"],
                                    hp["shrink"], args.label)
        oos_parts.append(scored.filter(pl.col("breakout_date").dt.year() == test_year))
    oos = pl.concat(oos_parts, how="diagonal_relaxed")
    s = oos["ret_score"].to_numpy()
    e = oos[args.label].to_numpy()
    d = oos["breakout_date"].to_numpy()
    merged_ic = spearman(s, e)
    merged_sp, merged_sp_t = quantile_spread(s, e)
    merged_top, merged_top_t, _ = top_k_ex(s, e)
    merged_dtop, merged_dtop_t, merged_n = daily_top_k_ex(s, e, d)
    merged_rb = random_baseline(s, e, d)
    print(f"  合并 OOS n           = {oos.height}")
    print(f"  合并 OOS IC          = {merged_ic:+.4f}")
    print(f"  合并 OOS Q5-Q1       = {merged_sp:+.3%} (t={merged_sp_t:+.2f})")
    print(f"  合并 OOS 日频 top-20 = {merged_dtop:+.3%} (t={merged_dtop_t:+.2f}, n={merged_n})")
    print(f"  随机零假设           = {merged_rb['null_top_mean']:+.3%} ± {merged_rb['null_top_std']:.3%} "
          f"(p={merged_rb['p_top']:.3f})")

    # ── 第四部分: 对照 —— 静态白名单 ──
    print("\n" + "=" * 78)
    print("四、对照: 静态白名单在同一批样本上的表现")
    print("=" * 78)
    from quantlab.patterns.signal_scorecard import VALID_BUY_SIGNALS
    wl = np.array([
        VALID_BUY_SIGNALS.get((p, sc), 0.0)
        for p, sc in zip(oos["pattern"].to_list(), oos["scale"].to_list())
    ], dtype=np.float64)
    wl_ic = spearman(wl, e)
    wl_top, wl_top_t, _ = top_k_ex(wl, e)
    wl_dtop, wl_dtop_t, _ = daily_top_k_ex(wl, e, d)
    print(f"  白名单 IC            = {wl_ic:+.4f}")
    print(f"  白名单 日频 top-20   = {wl_dtop:+.3%} (t={wl_dtop_t:+.2f})")
    print(f"  ⚠️ 白名单是从全样本挖的, 这里是**乐观上界**, 不是样本外成绩。")

    # ── 第五部分: 检索分数能否预测未来波动率 ──
    print("\n" + "=" * 78)
    print("五、检索分数 vs 未来波动率 (本仓库已知: 形态分数能预测波动率, 不能预测方向)")
    print("=" * 78)
    vol = panel["fwd"].std()  # 仅用于占位, 下面用真实波动率重算
    vol_panel = _add_forward_vol(oos, args.horizon)
    s_vol = vol_panel["ret_score"].to_numpy()
    fwd_vol = vol_panel["fwd_vol"].to_numpy()
    ic_vol = spearman(s_vol, fwd_vol)
    print(f"  合并 OOS IC(分数, 未来 10 日波动率) = {ic_vol:+.4f}")
    for year in sorted(set(vol_panel["breakout_date"].dt.year().to_list())):
        ys = vol_panel.filter(pl.col("breakout_date").dt.year() == year)
        ic_y = spearman(ys["ret_score"].to_numpy(), ys["fwd_vol"].to_numpy())
        print(f"    {year}: IC={ic_y:+.4f}  n={ys.height}")

    # ── 落盘 ──
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    res.write_parquet(out)
    print(f"\n结果 → {out}")


def _add_forward_vol(panel: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """给面板加「未来 H 日的日收益标准差」列 (波动率标签)。"""
    panel_path = ROOT / "data" / "sector_index" / "daily.parquet"
    df = pl.read_parquet(panel_path).with_columns(pl.col("date").cast(pl.Date)).sort(["thscode", "date"])
    df = df.with_columns(pl.col("ret").alias("_x")) if "ret" in df.columns else df.with_columns(
        (pl.col("close").pct_change().over("thscode")).alias("ret"))
    # 未来 H 日标准差: shift(-k) 的 rolling
    df = df.with_columns([
        pl.col("ret").shift(-k).over("thscode").alias(f"r{k}") for k in range(1, horizon + 1)
    ])
    cols = [f"r{k}" for k in range(1, horizon + 1)]
    df = df.with_columns(pl.concat_list(cols).list.std(ddof=1).alias("fwd_vol"))
    df = df.with_columns(pl.col("close").shift(-1).over("thscode").alias("next_open"))
    df = df.with_columns(
        (pl.col("close").shift(-(horizon + 1)).over("thscode") / pl.col("next_open")
         * (1 - 0.0031) - 1).alias("fwd2"))
    bench = df.group_by("date").agg(pl.col("fwd2").mean().alias("bench2"))
    df = df.join(bench, on="date", how="left")
    df = df.with_columns((pl.col("fwd2") - pl.col("bench2")).alias("ex2"))
    out = panel.join(
        df.select(["thscode", "date", "fwd_vol", "ex2"]).rename(
            {"thscode": "symbol", "date": "breakout_date"}),
        on=["symbol", "breakout_date"], how="left",
    )
    return out


if __name__ == "__main__":
    main()

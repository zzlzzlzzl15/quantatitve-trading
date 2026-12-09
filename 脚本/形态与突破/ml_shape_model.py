"""ML 形态信号 —— LightGBM vs 规则评分卡 的严格 walk-forward 对照实验。

实验问题
--------
在板块层突破事件上, 机器学习 (LightGBM 回归) 能否跑赢 `signal_scorecard.py`
固化的 (形态 × 级别) 规则评分卡?

口径 (与 脚本/形态与突破/validate_pattern_scale.py 完全一致, 不做任何改动):
  - 突破日 T 收盘确认 → T+1 开盘买入, 持有 H 日
  - 双边成本 FEE = 0.0011 + 0.002 = 0.31%
  - 绝对收益 fwd_H = close.shift(-(H+1)) / open.shift(-1) * (1 - FEE) - 1
  - 基准 = 同日全市场等权板块的平均 fwd_H
  - 超额 ex_H = fwd_H - bench_H
  - t = mean(ex) / (std(ex) / sqrt(n)), |t| > 2 视为显著

无未来数据红线
--------------
  1. 目标变量用 shift(-k) (向后取未来); 特征一律只用 T 日及之前的信息
     (rolling_mean / rolling_max / shift(+k) 均为后向窗口)。
  2. "形态历史频率"只统计 **当前突破日之前** 的事件 (含 5 年回看窗口)。
  3. 大盘状态用 asof-backward join (取突破日当日或之前最近的状态), 绝不用未来状态。
  4. 训练/测试按时间切分: 训练集全部早于测试集所在自然年的 1 月 1 日。
  5. 模型绝不在全样本上训练再在全样本上评估。
  6. 独立点时审计见 脚本/形态与突破/ml_shape_model_audit.py (截断面板重算, 逐位比对)。

用法:
  .venv/bin/python 脚本/形态与突破/ml_shape_model.py
  .venv/bin/python 脚本/形态与突破/ml_shape_model.py --folds 2024:2024,2025:2025,2026:2026
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.signal_scorecard import AVOID_SIGNALS, VALID_BUY_SIGNALS  # noqa: E402

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
REGIME_CSV = ROOT / "reports" / "market_regime" / "regime_daily.csv"
EVENTS_PARQUET = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
OUT_DIR = ROOT / "reports" / "pattern_events"
OUT_PARQUET = OUT_DIR / "ml_walkforward_results.parquet"
SC_PARQUET = OUT_DIR / "ml_walkforward_scorecard.parquet"
PRED_PARQUET = OUT_DIR / "ml_walkforward_predictions.parquet"

FEE = 0.0011 + 0.002
HORIZONS = [5, 10, 20, 40]
TARGET_H = 10  # 规则评分卡主口径 (ex_10)

# ---- 特征分组 (消融用) ----
# 注意: 事件表 wait_days 列 100% 为 null, 无法作为特征, 已剔除。
GEO_FEATS = [
    "pattern", "scale", "direction",
    "height_log", "height_pct", "volume_ratio", "formed_quality", "volume_confirmed",
]
MKT_FEATS = [
    "mom20", "mom60", "range20", "amt_ratio_20_60", "dist_high60",
    "xs_rank_mom20", "xs_rank_mom60", "atr_rel", "pat_hist_freq",
    "regime_state",
]
CAT_FEATS = ["pattern", "scale", "direction", "regime_state"]
NUM_FEATS_GEO = ["height_log", "height_pct", "volume_ratio", "formed_quality"]
NUM_FEATS_MKT = ["mom20", "mom60", "range20", "amt_ratio_20_60", "dist_high60",
                 "xs_rank_mom20", "xs_rank_mom60", "atr_rel", "pat_hist_freq"]

LGB_PARAMS = dict(
    objective="regression",
    num_leaves=31,
    learning_rate=0.05,
    n_estimators=500,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    min_child_samples=50,
    random_state=42,
    n_jobs=4,
    verbose=-1,
)


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def t_stat(ex) -> tuple[float, float, int]:
    """返回 (mean, t, n)。t = mean / (std / sqrt(n))。"""
    arr = np.asarray(ex, dtype="float64")
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0
    mean = float(arr.mean())
    if n < 5:
        return mean, 0.0, n
    sd = arr.std(ddof=1)
    if sd == 0:
        return mean, 0.0, n
    return mean, float(mean / (sd / np.sqrt(n))), n


def _rankdata(a: np.ndarray) -> np.ndarray:
    """简易平均秩 (避免引入 scipy 依赖)。"""
    a = np.asarray(a, dtype="float64")
    order = a.argsort()
    ranks = np.empty(len(a), dtype="float64")
    ranks[order] = np.arange(1, len(a) + 1, dtype="float64")
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    return (sums / cnt)[inv]


# --------------------------------------------------------------------------- #
# 1. 板块日线 → 前向收益 + 基准 + 点时特征
# --------------------------------------------------------------------------- #
def build_sector_panel(horizons: list[int]) -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET).with_columns(pl.col("date").cast(pl.Date))
    df = df.sort(["thscode", "date"])

    # ---- 前向收益 (唯一的未来方向 shift) ----
    df = df.with_columns(pl.col("open").shift(-1).over("thscode").alias("next_open"))
    for h in horizons:
        df = df.with_columns(
            (pl.col("close").shift(-(h + 1)).over("thscode") / pl.col("next_open")
             * (1 - FEE) - 1).alias(f"fwd_{h}")
        )

    # ---- 只用当日及之前数据的特征 ----
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(20).over("thscode") - 1).alias("mom20"),
        (pl.col("close") / pl.col("close").shift(60).over("thscode") - 1).alias("mom60"),
        ((pl.col("high") - pl.col("low")) / pl.col("close")).alias("_rng")
        .rolling_mean(20).over("thscode").alias("range20"),
        (pl.col("amount").rolling_mean(20).over("thscode")
         / pl.col("amount").rolling_mean(60).over("thscode")).alias("amt_ratio_20_60"),
        (pl.col("close") / pl.col("close").rolling_max(60).over("thscode") - 1).alias("dist_high60"),
    )

    # ATR14 / close —— 波动率状态
    prev_close = pl.col("close").shift(1).over("thscode")
    tr = pl.max_horizontal(
        pl.col("high") - pl.col("low"),
        (pl.col("high") - prev_close).abs(),
        (pl.col("low") - prev_close).abs(),
    )
    df = df.with_columns(tr.alias("_tr"))
    df = df.with_columns(
        (pl.col("_tr").rolling_mean(14).over("thscode") / pl.col("close")).alias("atr_rel")
    )

    # 横截面收益排名 (分位数): 当日全市场板块中的 mom20 / mom60 排名
    df = df.with_columns(
        pl.col("mom20").rank("average").over("date").alias("_r20"),
        pl.col("mom60").rank("average").over("date").alias("_r60"),
    )
    nsec = df.group_by("date").agg(pl.len().alias("_nsec"))
    df = df.join(nsec, on="date", how="left")
    df = df.with_columns(
        (pl.col("_r20") / pl.col("_nsec")).alias("xs_rank_mom20"),
        (pl.col("_r60") / pl.col("_nsec")).alias("xs_rank_mom60"),
    )
    return df


def add_bench(df: pl.DataFrame, horizons: list[int]) -> pl.DataFrame:
    """同日全市场等权板块基准 + 超额。"""
    bench = df.group_by("date").agg([
        pl.col(f"fwd_{h}").mean().alias(f"bench_{h}") for h in horizons
    ])
    out = df.join(bench, on="date", how="left")
    for h in horizons:
        out = out.with_columns((pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))
    return out


# --------------------------------------------------------------------------- #
# 2. 事件表 + 特征拼装
# --------------------------------------------------------------------------- #
FIVE_YEARS_DAYS = 365 * 5


def _prior_event_count_5y(df: pl.DataFrame) -> list[float]:
    """对每个事件, 统计同板块 **严格早于该突破日、且在 5 年回看窗口内** 的突破事件数。

    点时保证: 只统计 breakout_date < 当前突破日 的事件 (同日的其他形态事件不算),
    因此绝不含任何未来信息。

    df 需已按 (symbol, breakout_date) 排序。
    """
    sym = df["symbol"].to_numpy()
    dates = df["breakout_date"].to_numpy()
    out: list[float] = []
    i = 0
    n = len(df)
    window = np.timedelta64(FIVE_YEARS_DAYS, "D")
    while i < n:
        j = i
        while j < n and sym[j] == sym[i]:
            j += 1
        blk = dates[i:j]
        m = len(blk)
        for k in range(m):
            lo = np.searchsorted(blk, blk[k] - window, side="left")
            hi = np.searchsorted(blk, blk[k], side="left")   # 严格早于 blk[k]
            out.append(float(hi - lo))
        i = j
    return out


def build_dataset(horizons: list[int]) -> pl.DataFrame:
    ev = pl.read_parquet(EVENTS_PARQUET).with_columns(pl.col("breakout_date").cast(pl.Date))
    print(f"事件表: {ev.height} 条, {ev['symbol'].n_unique()} 板块, "
          f"{ev['breakout_date'].min()} ~ {ev['breakout_date'].max()}")

    panel = add_bench(build_sector_panel(horizons), horizons)
    panel_cols = (["thscode", "date", "mom20", "mom60", "range20", "amt_ratio_20_60",
                   "dist_high60", "xs_rank_mom20", "xs_rank_mom60", "atr_rel"]
                  + [f"ex_{h}" for h in horizons])
    df = ev.join(
        panel.select(panel_cols),
        left_on=["symbol", "breakout_date"], right_on=["thscode", "date"], how="inner",
    )
    print(f"与日线匹配成功的事件: {df.height} 条 (丢弃 {ev.height - df.height} 条无行情)")

    df = df.with_columns(pl.col("height").log1p().alias("height_log"))
    df = df.with_columns(
        pl.col("volume_confirmed").cast(pl.Int64).alias("volume_confirmed"),
        pl.col("formed_quality").cast(pl.Float64).alias("formed_quality"),
    )

    # ---- 形态历史频率 (只含当前突破日之前的事件) ----
    df = df.sort(["symbol", "breakout_date"])
    cnt = _prior_event_count_5y(df)
    df = df.with_columns(pl.Series("hist5", cnt, dtype=pl.Float64))
    df = df.with_columns((pl.col("hist5") / 5.0).alias("pat_hist_freq"))

    # ---- 大盘状态: asof backward (突破日当日或之前最近的状态) ----
    regime = pl.read_csv(REGIME_CSV, try_parse_dates=True).select(["date", "state"])
    regime = regime.with_columns(pl.col("date").cast(pl.Date)).sort("date")
    df = df.sort("breakout_date").join_asof(
        regime, left_on="breakout_date", right_on="date", strategy="backward",
    )
    df = df.rename({"state": "regime_state"}).with_columns(
        pl.col("regime_state").fill_null("UNKNOWN")
    )

    print(f"最终数据集: {df.height} 条; 每年事件数:")
    print(df.group_by(pl.col("breakout_date").dt.year().alias("y"))
            .agg(pl.len().alias("n")).sort("y"))

    return df


# --------------------------------------------------------------------------- #
# 3. 建模
# --------------------------------------------------------------------------- #
def fit_predict(train: pl.DataFrame, test: pl.DataFrame, feats: list[str],
                target: str = "ex_10"):
    import pandas as pd

    def prep(d: pl.DataFrame) -> "pd.DataFrame":
        p = d.select(feats).to_pandas()
        for c in CAT_FEATS:
            if c in p.columns:
                p[c] = p[c].astype("category")
        return p

    Xtr, ytr = prep(train), train[target].to_numpy()
    Xte = prep(test)
    ds = lgb.Dataset(Xtr, label=ytr,
                     categorical_feature=[c for c in CAT_FEATS if c in feats],
                     free_raw_data=False)
    booster = lgb.train(LGB_PARAMS, ds)
    return booster.predict(Xtr), booster.predict(Xte), booster


# --------------------------------------------------------------------------- #
# 4. 对照基线
# --------------------------------------------------------------------------- #
def scorecard_baseline(test: pl.DataFrame) -> list[dict]:
    """规则评分卡在 **同一测试折** 上的 ex_10 与 t。"""
    rows = []
    combos = [(p, s, w, "buy") for (p, s), w in VALID_BUY_SIGNALS.items()]
    combos += [(p, s, 0.0, "avoid") for (p, s) in sorted(AVOID_SIGNALS)]
    for p, s, w, kind in combos:
        sub = test.filter((pl.col("pattern") == p) & (pl.col("scale") == s))
        m, t, n = t_stat(sub["ex_10"].to_numpy())
        rows.append({"group": f"{kind}:{p}|{s}", "kind": kind, "pattern": p, "scale": s,
                     "weight": w, "n": n, "ex_10": m, "t_10": t})
    # 合并口径
    pairs = list(zip(test["pattern"].to_list(), test["scale"].to_list()))
    buy_mask = np.array([(p, s) in VALID_BUY_SIGNALS for p, s in pairs])
    avoid_mask = np.array([(p, s) in AVOID_SIGNALS for p, s in pairs])
    ex = test["ex_10"].to_numpy()
    for name, mask in [("buy_all", buy_mask),
                       ("avoid_all", avoid_mask),
                       ("buy_minus_avoid", buy_mask & ~avoid_mask),
                       ("all_events_equalweight", np.ones(len(ex), dtype=bool))]:
        m, t, n = t_stat(ex[mask])
        rows.append({"group": name, "kind": "combo", "pattern": None, "scale": None,
                     "weight": None, "n": n, "ex_10": m, "t_10": t})
    return rows


def ml_portfolio(test: pl.DataFrame, pred: np.ndarray, target: str = "ex_10",
                 top_n: int = 20, n_null: int = 200, seed: int = 0) -> dict:
    """组合构造 + 随机分数零假设基线。

       A) 折内全局 top-N (任务书指定口径)
       B) 每个交易日 top-N (日频组合, 更接近实盘)

    **关键**: 日频 top-N 构造本身带有"事件数少的交易日被过度加权"的负偏误
    (见 docs/ML_SHAPE_EXPERIMENT.md)。因此同时给出 **随机分数** 的零假设分布,
    只有超出该分布才算模型真的贡献了信息。
    """
    ex = test[target].to_numpy()
    out = {}
    rng = np.random.default_rng(seed)

    # ---- A) 折内全局 top-N ----
    order = np.argsort(-pred)
    take = order[:top_n]
    m, t, n = t_stat(ex[take])
    out.update({"global_n": n, "global_ex": m, "global_t": t,
                "global_pred_mean": float(pred[take].mean())})

    # ---- B) 每个交易日 top-N ----
    d = test.with_columns(pl.Series("pred", pred))
    d = d.with_columns(
        pl.col("pred").rank("ordinal", descending=True).over("breakout_date").alias("_rk")
    )
    d = d.filter(pl.col("_rk") <= top_n)
    m, t, n = t_stat(d[target].to_numpy())
    out.update({"daily_n": n, "daily_ex": m, "daily_t": t})

    # ---- 零假设: 随机分数 ----
    n_rows = test.height
    g_null, d_null = [], []
    for _ in range(n_null):
        sc = rng.random(n_rows)
        mm, _, _ = t_stat(ex[np.argsort(-sc)[:top_n]])
        g_null.append(mm)
        dd = test.with_columns(pl.Series("_sc", sc)).with_columns(
            pl.col("_sc").rank("ordinal", descending=True).over("breakout_date").alias("_rk")
        ).filter(pl.col("_rk") <= top_n)
        mm, _, _ = t_stat(dd[target].to_numpy())
        d_null.append(mm)
    g_null = np.array(g_null)
    d_null = np.array(d_null)
    out.update({
        "null_global_ex": float(g_null.mean()),
        "null_global_p05": float(np.percentile(g_null, 5)),
        "null_global_p95": float(np.percentile(g_null, 95)),
        "null_global_pvalue": float((g_null <= out["global_ex"]).mean()),
        "null_daily_ex": float(d_null.mean()),
        "null_daily_p05": float(np.percentile(d_null, 5)),
        "null_daily_p95": float(np.percentile(d_null, 95)),
        "null_daily_pvalue": float((d_null <= out["daily_ex"]).mean()),
    })
    return out


# --------------------------------------------------------------------------- #
# 5. 主流程
# --------------------------------------------------------------------------- #
def run_fold(df: pl.DataFrame, train_end: str, test_year: int, top_n: int,
             target: str = "ex_10"):
    te = df.filter(pl.col("breakout_date").dt.year() == test_year)
    tr = df.filter(pl.col("breakout_date") < pl.lit(train_end).str.to_date())
    # 去掉没有标签的行 (样本尾部未来数据不足) —— 否则 LightGBM 会静默丢弃、
    # 且组合构造会把"无标签事件"当成可选标的。
    tr = tr.drop_nulls(subset=[target])
    te = te.drop_nulls(subset=[target])
    res = {"fold": f"train<{train_end} -> test {test_year}",
           "train_start": str(tr["breakout_date"].min()),
           "train_end": str(tr["breakout_date"].max()),
           "test_year": test_year, "n_train": tr.height, "n_test": te.height}

    sc_rows = []
    for r in scorecard_baseline(te):
        sc_rows.append({"fold": res["fold"], "test_year": test_year, **r})

    variants = {"card": ["pattern", "scale", "direction"],
                "geo": list(GEO_FEATS), "mkt": list(MKT_FEATS),
                "all": list(GEO_FEATS + MKT_FEATS)}
    full = None
    preds_store: dict[str, tuple[pl.DataFrame, np.ndarray]] = {}
    for vname, feats in variants.items():
        nums = [c for c in feats if c in NUM_FEATS_GEO + NUM_FEATS_MKT]
        tr2 = tr.drop_nulls(subset=nums)
        te2 = te.drop_nulls(subset=nums)
        if tr2.height < 200 or te2.height == 0:
            res[f"{vname}_skipped"] = True
            continue
        pred_tr, pred_te, booster = fit_predict(tr2, te2, feats, target=target)
        m_tr, t_tr, _ = t_stat(pred_tr)
        m_y, t_y, _ = t_stat(tr2[target].to_numpy())
        res[f"{vname}_train_pred_t"] = t_tr          # 训练集内拟合 t (泄漏探针)
        res[f"{vname}_train_label_t"] = t_y          # 训练期标签自身 t
        res[f"{vname}_train_pred_ex"] = m_tr
        res[f"{vname}_train_ic"] = float(
            np.corrcoef(_rankdata(pred_tr), _rankdata(tr2[target].to_numpy()))[0, 1])

        pf = ml_portfolio(te2, pred_te, target=target, top_n=top_n)
        for k, v in pf.items():
            res[f"{vname}_{k}"] = v

        y_te = te2[target].to_numpy()
        res[f"{vname}_ic_pearson"] = float(np.corrcoef(pred_te, y_te)[0, 1])
        res[f"{vname}_ic_spearman"] = float(
            np.corrcoef(_rankdata(pred_te), _rankdata(y_te))[0, 1])
        # 预测分组的实际 ex_10 (五分位)
        q = np.quantile(pred_te, [0.2, 0.4, 0.6, 0.8])
        bin_id = np.digitize(pred_te, q)
        for b in range(5):
            sel = bin_id == b
            mm, tt, nn = t_stat(y_te[sel])
            res[f"{vname}_q{b+1}_ex"] = mm
            res[f"{vname}_q{b+1}_n"] = nn
        # 多空价差 (最高分位 - 最低分位) —— 无组合构造偏误的预测力度量
        spread = y_te[bin_id == 4].mean() - y_te[bin_id == 0].mean()
        res[f"{vname}_q5_q1_spread"] = float(spread)

        if vname == "all":
            full = (booster, te2, pred_te)
            imp = booster.feature_importance("gain")
            names = booster.feature_name()
            top_imp = sorted(zip(names, imp), key=lambda x: -x[1])[:15]
            res["top15_features"] = json.dumps(
                [{"feature": n, "gain": float(g)} for n, g in top_imp], ensure_ascii=False)
        preds_store[vname] = (te2, pred_te)

    # ---- 附加实验: 在规则评分卡的"有效买点"池内, ML 能否进一步排序? ----
    pairs_tr = list(zip(tr["pattern"].to_list(), tr["scale"].to_list()))
    pairs_te = list(zip(te["pattern"].to_list(), te["scale"].to_list()))
    tr_buy = tr.filter(pl.Series([(p, s) in VALID_BUY_SIGNALS for p, s in pairs_tr]))
    te_buy = te.filter(pl.Series([(p, s) in VALID_BUY_SIGNALS for p, s in pairs_te]))
    if tr_buy.height >= 300 and te_buy.height >= 30:
        nums = NUM_FEATS_GEO + NUM_FEATS_MKT
        trb = tr_buy.drop_nulls(subset=nums)
        teb = te_buy.drop_nulls(subset=nums)
        feats = list(GEO_FEATS + MKT_FEATS)
        p_tr, p_te, _ = fit_predict(trb, teb, feats, target=target)
        res["scpool_train_n"] = trb.height
        res["scpool_test_n"] = teb.height
        res["scpool_train_ic"] = float(
            np.corrcoef(_rankdata(p_tr), _rankdata(trb[target].to_numpy()))[0, 1])
        res["scpool_test_ic"] = float(
            np.corrcoef(_rankdata(p_te), _rankdata(teb[target].to_numpy()))[0, 1])
        # 池内取预测最高的一半 (对比池内整体)
        half = teb.height // 2
        idx = np.argsort(-p_te)[:half]
        m, t, n = t_stat(teb[target].to_numpy()[idx])
        res["scpool_top_half_ex"] = m
        res["scpool_top_half_t"] = t
        res["scpool_top_half_n"] = n
        m, t, n = t_stat(teb[target].to_numpy())
        res["scpool_all_ex"] = m
        res["scpool_all_t"] = t
        res["scpool_all_n"] = n
    return res, sc_rows, full, preds_store, te


def pooled_summary(preds_store: dict[str, list[tuple[pl.DataFrame, np.ndarray]]],
                   sc_rows: list[dict], top_n: int, n_null: int = 500,
                   seed: int = 7,
                   fold_tests: list[pl.DataFrame] | None = None) -> dict:
    """把 3 个测试折的 OOS 结果合并成一条总体结论。

    - 全局 top-N: 每折取 top-N, 再合并 (每折独立选股, 折间不混合)
    - 日频 top-N: 每折按日选, 合并
    - 零假设: 同一折内用随机分数做同样的选股, 重复 n_null 次 (统计量口径完全一致)
    """
    res = {"fold": "POOLED(2024-2026 OOS)", "test_year": 0}
    rng = np.random.default_rng(seed)
    for vname, lst in preds_store.items():
        if not lst:
            continue
        # ---- 全局 top-N ----
        picks, exs = [], []
        for te2, pred in lst:
            ex = te2["ex_10"].to_numpy()
            exs.append(ex)
            picks.append(ex[np.argsort(-pred)[:top_n]])
        m, t, n = t_stat(np.concatenate(picks))
        res[f"{vname}_global_pooled_ex"] = m
        res[f"{vname}_global_pooled_t"] = t
        res[f"{vname}_global_pooled_n"] = n
        nulls = []
        for _ in range(n_null):
            sel = [ex[np.argsort(-rng.random(len(ex)))[:top_n]] for ex in exs]
            nulls.append(np.concatenate(sel).mean())
        nulls = np.array(nulls)
        res[f"{vname}_global_pooled_null_ex"] = float(nulls.mean())
        res[f"{vname}_global_pooled_p"] = float((nulls <= m).mean())

        # ---- 日频 top-N ----
        dpicks, dfull = [], []
        for te2, pred in lst:
            d = te2.with_columns(pl.Series("_sc", pred)).with_columns(
                pl.col("_sc").rank("ordinal", descending=True).over("breakout_date").alias("_rk")
            ).filter(pl.col("_rk") <= top_n)
            dpicks.append(d["ex_10"].to_numpy())
            dfull.append(te2)
        m, t, n = t_stat(np.concatenate(dpicks))
        res[f"{vname}_daily_pooled_ex"] = m
        res[f"{vname}_daily_pooled_t"] = t
        res[f"{vname}_daily_pooled_n"] = n
        nulls = []
        for _ in range(n_null):
            sel = []
            for te2 in dfull:
                sc = rng.random(te2.height)
                dd = te2.with_columns(pl.Series("_sc", sc)).with_columns(
                    pl.col("_sc").rank("ordinal", descending=True)
                    .over("breakout_date").alias("_rk")
                ).filter(pl.col("_rk") <= top_n)
                sel.append(dd["ex_10"].to_numpy())
            nulls.append(np.concatenate(sel).mean())
        nulls = np.array(nulls)
        res[f"{vname}_daily_pooled_null_ex"] = float(nulls.mean())
        res[f"{vname}_daily_pooled_p"] = float((nulls <= m).mean())

        # 合并 OOS 的 IC 与多空价差
        ys = np.concatenate([te2["ex_10"].to_numpy() for te2, _ in lst])
        ps = np.concatenate([pred for _, pred in lst])
        res[f"{vname}_pooled_ic_spearman"] = float(
            np.corrcoef(_rankdata(ps), _rankdata(ys))[0, 1])
        q = np.quantile(ps, [0.2, 0.4, 0.6, 0.8])
        b = np.digitize(ps, q)
        q5, q1 = ys[b == 4], ys[b == 0]
        res[f"{vname}_pooled_q5_q1_spread"] = float(q5.mean() - q1.mean())
        # Welch 两样本 t (Q5 vs Q1)
        se = np.sqrt(q5.var(ddof=1) / len(q5) + q1.var(ddof=1) / len(q1))
        res[f"{vname}_pooled_q5_q1_t"] = float(
            (q5.mean() - q1.mean()) / se) if se > 0 else 0.0

    # 规则评分卡合并 (用**事件级**数据, 不能平均各折的均值)
    if fold_tests:
        ex_all = np.concatenate([te["ex_10"].to_numpy() for te in fold_tests])
        pats = [(p, s) for te in fold_tests
                for p, s in zip(te["pattern"].to_list(), te["scale"].to_list())]
        buy = np.array([(p, s) in VALID_BUY_SIGNALS for p, s in pats])
        avoid = np.array([(p, s) in AVOID_SIGNALS for p, s in pats])
        for g, mask in [("buy_all", buy), ("avoid_all", avoid),
                        ("buy_minus_avoid", buy & ~avoid),
                        ("all_events_equalweight", np.ones(len(ex_all), dtype=bool))]:
            m, t, n = t_stat(ex_all[mask])
            res[f"sc_{g}_pooled_ex"] = m
            res[f"sc_{g}_pooled_t"] = t
            res[f"sc_{g}_pooled_n"] = n
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="2024:2024,2025:2025,2026:2026",
                    help="每折格式 test_year:train_end_year, 形如 2024:2024")
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--target-h", type=int, default=10)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_dataset(HORIZONS)
    target = f"ex_{args.target_h}"

    folds = sorted((int(a.split(":")[1]), int(a.split(":")[0]))
                   for a in args.folds.split(","))

    all_rows: list[dict] = []
    sc_rows: list[dict] = []
    detail_rows: list[pl.DataFrame] = []
    preds_all: dict[str, list[tuple[pl.DataFrame, np.ndarray]]] = {}
    fold_tests: list[pl.DataFrame] = []
    for train_end_year, test_year in folds:
        print(f"\n=== fold: train < {train_end_year}-01-01 -> test {test_year} ===")
        r, scr, full, ps, te_fold = run_fold(df, f"{train_end_year}-01-01", test_year,
                                             args.top_n, target=target)
        fold_tests.append(te_fold)
        for k, v in ps.items():
            preds_all.setdefault(k, []).append(v)
        all_rows.append(r)
        sc_rows += scr
        booster, te2, pred = full
        detail_rows.append(
            te2.select(["symbol", "pattern", "scale", "direction", "breakout_date",
                        "ex_5", "ex_10", "ex_20", "ex_40"])
            .with_columns(pl.Series("pred", pred),
                          pl.lit(test_year).alias("test_year"))
        )
        print(f"  n_train={r['n_train']}  n_test={r['n_test']}")
        print(f"  [all] train_pred_t={r['all_train_pred_t']:.2f} | "
              f"OOS global_top{args.top_n}: ex={r['all_global_ex']*100:.3f}% "
              f"t={r['all_global_t']:.2f} (null {r['all_null_global_ex']*100:.3f}%, "
              f"p={r['all_null_global_pvalue']:.3f}) | daily_top: ex={r['all_daily_ex']*100:.3f}% "
              f"t={r['all_daily_t']:.2f} (null {r['all_null_daily_ex']*100:.3f}%, "
              f"p={r['all_null_daily_pvalue']:.3f}) | IC={r['all_ic_spearman']:.3f}")

    pooled = pooled_summary(preds_all, sc_rows, args.top_n, fold_tests=fold_tests)
    all_rows.append(pooled)
    print("\n=== POOLED (2024-2026 OOS) ===")
    for v in ["card", "geo", "mkt", "all"]:
        if f"{v}_global_pooled_t" not in pooled:
            continue
        print(f"  [{v:4s}] global_top{args.top_n}: ex={pooled[f'{v}_global_pooled_ex']*100:+.3f}% "
              f"t={pooled[f'{v}_global_pooled_t']:+.2f} (null {pooled[f'{v}_global_pooled_null_ex']*100:+.3f}%, "
              f"p={pooled[f'{v}_global_pooled_p']:.3f}) | daily_top: "
              f"ex={pooled[f'{v}_daily_pooled_ex']*100:+.3f}% "
              f"t={pooled[f'{v}_daily_pooled_t']:+.2f} "
              f"(null {pooled[f'{v}_daily_pooled_null_ex']*100:+.3f}%, "
              f"p={pooled[f'{v}_daily_pooled_p']:.3f}) | IC={pooled[f'{v}_pooled_ic_spearman']:+.3f}")
    for g in ["buy_all", "avoid_all", "buy_minus_avoid", "all_events_equalweight"]:
        if f"sc_{g}_pooled_t" in pooled:
            print(f"  [规则评分卡] {g:22s} ex={pooled[f'sc_{g}_pooled_ex']*100:+.3f}% "
                  f"t={pooled[f'sc_{g}_pooled_t']:+.2f} n={pooled[f'sc_{g}_pooled_n']}")

    results = pl.DataFrame(all_rows)
    results.write_parquet(OUT_PARQUET)
    pl.DataFrame(sc_rows).write_parquet(SC_PARQUET)
    pl.concat(detail_rows, how="vertical_relaxed").write_parquet(PRED_PARQUET)
    print(f"\n已保存 {OUT_PARQUET} / {SC_PARQUET} / {PRED_PARQUET}")
    return results


if __name__ == "__main__":
    main()

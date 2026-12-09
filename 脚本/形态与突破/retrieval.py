"""形态检索层 —— 用「历史相似片段」代替「静态白名单」估计形态的后续收益。

## 为什么需要这一层

本仓库已有的形态层结论 (docs/SHAPE_SCORE_POSITION_SIZING.md §2, docs/ML_SHAPE_EXPERIMENT.md):

1. **(形态 × 级别) 白名单逐年翻号** —— 17 个组合里只有 1 个符号稳定,
   静态查表在样本外不可靠 (walk-forward 端到端 +21.19% → -9.27%)。
2. **机器学习也救不了** —— LightGBM 样本外 IC = +0.014, top-20 t = +0.29,
   与随机零假设无差异。
3. **唯一稳定的量是波动率** —— 形态分数预测未来波动的 IC 5/5 年为正。

问题的根源: 上面两条都在问「**这个 (形态, 级别) 组合好不好**」,
而白名单翻号恰恰说明答案**依赖上下文** (大盘状态、板块位置、突破前的形态形状)。
把「组合」换成「**这次突破的完整上下文**」, 再去历史里找**点时可得**的相似样本,
就能把「翻号」变成「条件化」。

所以本模块做的是 **kNN 条件均值估计**, 不是分类, 不是打分, 不是预测:

    retrieval_score(event) = Σ_j w_j · ex_H(j) / Σ_j w_j
    w_j ∝ 1 / (d(i, j) + eps)
    j 必须在 event 发生**之前**就已经**走完 H 日** (标签点时可知的硬约束)

## 三种邻域定义 (由粗到细, 全部点时)

| 模式 | 候选集 | 含义 |
|---|---|---|
| `global` | 全部历史事件 | 纯形状相似, 不看形态类别 |
| `bucket` | 同 (direction, pattern, scale) | 「同形态同级别」的局部条件均值 |
| `regime` | 同 (direction, pattern, scale) + 同大盘状态 | 直接检验「翻号是不是状态造成的」 |

`bucket` / `regime` 的候选集小很多 → 条件均值方差大, 所以**必须做贝叶斯收缩**
(向该组的点时历史均值收缩, 收缩强度由 `shrink` 控制), 否则小样本组会给出极端值。

## 描述子 (descriptor)

三段拼起来, 每段各自 z 标准化, 保证各段权重相当:

| 段 | 维度 | 内容 |
|---|---:|---|
| `shape` | 20 | 形态形成日 → 突破日的收盘路径, 按时间**重采样**成 20 点 (捕捉几何轮廓: 双底是 U, 头肩是 W) |
| `action` | 20 | 突破前 40 根的收盘路径 (捕捉突破前的走势与动能) |
| `ctx` | 5 | mom20 / mom60 / 振幅20 / 量比 / 距 60 日高点距离 (捕捉市场与板块状态) |

`shape` + `action` 各自 z 标准化后再除以 √L → 每段的平方范数 = 1,
于是「每段权重相等」这件事在欧氏距离里自动成立, 不需要手工调参。
`ctx` 在**全样本**上 z 标准化后乘 `ctx_weight` (默认 1.0) 加进去。

> **ATR 归一化在哪**: z 标准化已经消掉了价格量纲 (均值/标准差),
> 而 ATR 决定的是「这个幅度算不算大」—— 绝对幅度的判据才需要 ATR。
> 这里形状段用相对形状, 幅度信息放在 `ctx` 的振幅项里 (振幅 = range / ATR)。

## 无未来数据的三重保证

1. **形状窗口只到突破日收盘** —— `formed_date → breakout_date`, 不含突破日之后任何一根 K 线。
2. **枢轴确认滞后** —— 颈线由 `confirmed_at = pivot_at + right` 的枢轴算出
   (见 脚本/形态与突破/pivots.py), 突破日本身收盘才可知。
3. **邻域标签点时可得** —— 邻域事件 j 的标签 `ex_H(j)` 用到 `breakout_date_j` 之后
   第 `H+1` 根 K 线的收盘价, 所以硬性要求 `ready_date_j <= query_date`,
   晚于这一天的事件一律不是候选。

## 用法

    from quantlab.patterns.retrieval import build_event_panel, apply_retrieval_scores
    panel = build_event_panel(horizon=10)
    panel = apply_retrieval_scores(panel, mode="bucket", k=50)
    # panel 多了 ret_score / ret_n / ret_support 列
"""
from __future__ import annotations
import sys

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
EVENTS_PARQUET = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
REGIME_CSV = ROOT / "reports" / "market_regime" / "regime_daily.csv"

FEE = 0.0011 + 0.002          # 双边成本 0.31% (与 validate_breakouts.py 一致)

SHAPE_POINTS = 20             # 形态轮廓采样点数
ACTION_POINTS = 20            # 突破前走势采样点数
ACTION_WINDOW = 40            # 突破前取多少根
ATR_WINDOW = 14
CTX_NAMES = ("mom20", "mom60", "amp20", "volratio", "dist_hi60")


# ──────────────────────────────────────────────────────────────────────────
# 描述子构造
# ──────────────────────────────────────────────────────────────────────────

def _znorm_rows(x: np.ndarray) -> np.ndarray:
    """把每行标准化成均值 0、标准差 1, 并除以 √D —— 使每段的平方范数恒为 1。

    这样「形态轮廓段」与「走势段」在欧氏距离里自动等权, 不需要手工配权重。
    常量行 (标准差 0) 整行置 0 —— 没有形状就没有信息, 而不是产生 NaN。
    """
    if x.size == 0:
        return x
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    degenerate = sd < 1e-12
    sd = np.where(degenerate, 1.0, sd)
    out = (x - mu) / sd
    out = np.where(degenerate, 0.0, out)
    return out / np.sqrt(max(x.shape[1], 1))


def _resample_path(path: np.ndarray, n: int) -> np.ndarray:
    """把任意长度的价格路径按时间线性重采样成 n 个点。

    重采样 (而不是截断/填充) 是为了让「双底的 U 形」在不同持续时间下可比 ——
    双底可能 10 根也可能 40 根, 但形状轮廓应该一样。
    """
    if path.size == 0:
        return np.zeros(n, dtype=np.float64)
    if path.size == 1:
        return np.full(n, float(path[0]), dtype=np.float64)
    src = np.linspace(0.0, 1.0, path.size)
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, path).astype(np.float64)


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = ATR_WINDOW) -> np.ndarray:
    """滚动 ATR (不含未来数据: 只用截至当日的 TR 均值)。"""
    n = close.size
    if n == 0:
        return np.zeros(0)
    prev = np.concatenate(([close[0]], close[:-1]))
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    out = np.zeros(n)
    for i in range(n):
        lo = max(0, i - window + 1)
        out[i] = tr[lo:i + 1].mean()
    return out


@dataclass
class _SectorSeries:
    """单个板块的行情序列 (numpy 视图, 便于按事件窗口取切片)。"""
    symbol: str
    dates: np.ndarray          # datetime64[D]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    atr: np.ndarray
    _index: dict = field(default_factory=dict, repr=False)


def _load_sector_series(panel: pl.DataFrame) -> dict[str, _SectorSeries]:
    df = panel.with_columns(pl.col("date").cast(pl.Date)).sort(["thscode", "date"])
    out: dict[str, _SectorSeries] = {}
    for key, g in df.partition_by("thscode", as_dict=True).items():
        sym = str(key[0] if isinstance(key, tuple) else key)
        close = g["close"].to_numpy().astype(np.float64)
        high = g["high"].to_numpy().astype(np.float64)
        low = g["low"].to_numpy().astype(np.float64)
        out[sym] = _SectorSeries(
            symbol=sym,
            dates=g["date"].to_numpy().astype("datetime64[D]"),
            open=g["open"].to_numpy().astype(np.float64),
            high=high, low=low, close=close,
            volume=g["volume"].to_numpy().astype(np.float64),
            atr=_atr(high, low, close),
        )
    return out


# ──────────────────────────────────────────────────────────────────────────
# 事件面板 (描述子 + 标签)
# ──────────────────────────────────────────────────────────────────────────

def _forward_labels(panel: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """前瞻收益与基准 (口径与 validate_breakouts.py 逐字一致)。

    fwd_H = close[T+H+1] / open[T+1] · (1 - FEE) - 1
    bench = 同日**全市场等权板块**的平均 fwd_H
    """
    df = panel.with_columns(pl.col("date").cast(pl.Date)).sort(["thscode", "date"])
    df = df.with_columns(pl.col("open").shift(-1).over("thscode").alias("next_open"))
    df = df.with_columns(
        (pl.col("close").shift(-(horizon + 1)).over("thscode") / pl.col("next_open")
         * (1 - FEE) - 1).alias("fwd")
    )
    bench = df.group_by("date").agg(pl.col("fwd").mean().alias("bench"))
    return df.select(["thscode", "date", "fwd", "next_open"]).join(bench, on="date", how="left")


def _load_regime_map() -> dict[date, str]:
    if not REGIME_CSV.exists():
        return {}
    reg = pl.read_csv(REGIME_CSV, try_parse_dates=True)
    if reg.schema.get("date") != pl.Date:
        reg = reg.with_columns(pl.col("date").cast(pl.Date))
    return dict(zip(reg["date"].to_list(), reg["state"].to_list()))


def build_event_panel(
    *,
    horizon: int = 10,
    events_path: Path | str = EVENTS_PARQUET,
    panel_path: Path | str = SECTOR_PARQUET,
) -> pl.DataFrame:
    """构造事件面板: 事件 + 描述子 + 前瞻标签 + 点时可用日。

    返回列:
      symbol/pattern/direction/scale/breakout_date/formed_date
      fwd / bench / ex          前瞻收益、基准、超额
      ready_date                该事件的标签在何日才点时可知
      shape_0..19 / action_0..19 / ctx_*   描述子各段
      reg_state                 突破日的大盘状态 (缺失 ⇒ "unknown")
    """
    panel = pl.read_parquet(panel_path)
    series = _load_sector_series(panel)
    ev = pl.read_parquet(events_path).with_columns(pl.col("breakout_date").cast(pl.Date))
    ev = ev.with_columns(pl.col("formed_date").cast(pl.Date, strict=False))
    fwd = _forward_labels(panel, horizon).rename({"thscode": "symbol", "date": "breakout_date"})
    ev = ev.join(fwd.select(["symbol", "breakout_date", "fwd", "bench"]),
                 on=["symbol", "breakout_date"], how="left")
    ev = ev.with_columns((pl.col("fwd") - pl.col("bench")).alias("ex"))

    shape_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    ctx_rows: list[np.ndarray] = []
    ready_dates: list[date] = []
    regimes: list[str] = []

    reg_map = _load_regime_map()

    for row in ev.iter_rows(named=True):
        sym = row["symbol"]
        s = series.get(sym)
        if s is None:
            shape_rows.append(np.zeros(SHAPE_POINTS))
            action_rows.append(np.zeros(ACTION_POINTS))
            ctx_rows.append(np.zeros(len(CTX_NAMES)))
            ready_dates.append(row["breakout_date"])
            regimes.append("unknown")
            continue

        bd = row["breakout_date"]
        bi = int(np.searchsorted(s.dates, np.datetime64(bd, "D")))
        bi = max(0, min(bi, s.close.size - 1))
        # 标签用到的最后一根 K 线 = 突破日之后第 (H+1) 根 ⇒ ready_date 取那一根的日期
        ri = min(bi + horizon + 1, s.close.size - 1)
        ready_dates.append(s.dates[ri].astype(date))

        # 形态轮廓: formed_date → breakout_date
        fd = row["formed_date"]
        lo = max(0, bi - ACTION_WINDOW)
        if fd is not None:
            fi = int(np.searchsorted(s.dates, np.datetime64(fd, "D")))
            if 0 <= fi < bi:
                lo = fi
        path = s.close[lo:bi + 1]
        shape_rows.append(_resample_path(path, SHAPE_POINTS))

        # 突破前走势
        a_lo = max(0, bi - ACTION_WINDOW + 1)
        action_rows.append(_resample_path(s.close[a_lo:bi + 1], ACTION_POINTS))

        # 上下文
        c = s.close
        mom20 = (c[bi] / c[bi - 20] - 1.0) if bi >= 20 else 0.0
        mom60 = (c[bi] / c[bi - 60] - 1.0) if bi >= 60 else 0.0
        hi_win, lo_win = max(0, bi - 19), bi + 1
        rng = s.high[hi_win:lo_win] - s.low[hi_win:lo_win]
        range20 = float(rng.mean()) if rng.size else 0.0
        atr_v = float(s.atr[bi]) if bi < s.atr.size else 0.0
        amp = range20 / atr_v if atr_v > 1e-12 else 0.0
        hi60 = float(c[max(0, bi - 59):bi + 1].max())
        dist_hi = (c[bi] / hi60 - 1.0) if hi60 > 1e-12 else 0.0
        vr = float(row["volume_ratio"]) if row["volume_ratio"] is not None else 1.0
        ctx_rows.append([mom20, mom60, amp, vr, dist_hi])

        regimes.append(reg_map.get(bd, "unknown"))

    shape_z = _znorm_rows(np.asarray(shape_rows, dtype=np.float64))
    action_z = _znorm_rows(np.asarray(action_rows, dtype=np.float64))
    ctx_mat = np.nan_to_num(np.asarray(ctx_rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    ctx_mu = ctx_mat.mean(axis=0)
    ctx_sd = ctx_mat.std(axis=0)
    ctx_sd = np.where(ctx_sd < 1e-12, 1.0, ctx_sd)
    ctx_z = (ctx_mat - ctx_mu) / ctx_sd / np.sqrt(len(CTX_NAMES))

    ev = ev.with_columns([
        pl.Series("ready_date", ready_dates),
        pl.Series("reg_state", regimes),
    ])
    for i in range(SHAPE_POINTS):
        ev = ev.with_columns(pl.Series(f"shape_{i}", shape_z[:, i]))
    for i in range(ACTION_POINTS):
        ev = ev.with_columns(pl.Series(f"action_{i}", action_z[:, i]))
    for i, nm in enumerate(CTX_NAMES):
        ev = ev.with_columns(pl.Series(f"ctx_{nm}", ctx_z[:, i]))

    return ev


# ──────────────────────────────────────────────────────────────────────────
# 点时 kNN
# ──────────────────────────────────────────────────────────────────────────

def _group_codes(panel: pl.DataFrame, mode: str) -> np.ndarray:
    """把事件映射成组号 (int)。global 模式全部同组。"""
    if mode == "global":
        return np.zeros(panel.height, dtype=np.int64)
    if mode == "bucket":
        keys = [f"{d}|{p}|{s}" for d, p, s in zip(
            panel["direction"].to_list(), panel["pattern"].to_list(), panel["scale"].to_list())]
    elif mode == "regime":
        keys = [f"{d}|{p}|{s}|{r}" for d, p, s, r in zip(
            panel["direction"].to_list(), panel["pattern"].to_list(),
            panel["scale"].to_list(), panel["reg_state"].to_list())]
    else:
        raise ValueError(f"unknown mode: {mode}")
    lookup: dict[str, int] = {}
    codes = np.empty(len(keys), dtype=np.int64)
    for i, key in enumerate(keys):
        codes[i] = lookup.setdefault(key, len(lookup))
    return codes


def point_in_time_knn(
    desc: np.ndarray,
    ready_date: np.ndarray,
    query_date: np.ndarray,
    *,
    k: int = 50,
    group_codes: np.ndarray | None = None,
    block: int = 256,
    exclude_self: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """点时 k 近邻。

    参数
    ----
    desc        (n, D) 描述子
    ready_date  (n,)    每个候选的标签点时可知日 (datetime64[D])
    query_date  (n,)    每个查询的日期 (datetime64[D])

    返回
    ----
    idx   (n, k) 最近邻下标 (-1 表示不足 k 个)
    dist  (n, k) 对应距离

    **点时硬约束**: 候选 j 只有在 `ready_date[j] <= query_date[i]` 时才是合法邻居。
    标签用到了突破日之后 H+1 个交易日的价格, 早于这一天就等于用了未来数据。
    """
    n = desc.shape[0]
    idx_out = np.full((n, k), -1, dtype=np.int32)
    dist_out = np.full((n, k), np.inf, dtype=np.float64)
    if n == 0 or k <= 0:
        return idx_out, dist_out

    order = np.argsort(query_date, kind="stable")
    desc_sq = (desc ** 2).sum(axis=1)

    for start in range(0, n, block):
        stop = min(start + block, n)
        q_idx = order[start:stop]
        qd = query_date[q_idx]
        pool = np.flatnonzero(ready_date <= qd[0])
        if pool.size == 0:
            continue
        P = desc[pool]
        Q = desc[q_idx]
        # 距离平方 = |q|^2 + |p|^2 - 2 q·p
        D = desc_sq[q_idx][:, None] + desc_sq[pool][None, :] - 2.0 * (Q @ P.T)
        np.maximum(D, 0.0, out=D)
        if group_codes is not None:
            same = group_codes[q_idx][:, None] == group_codes[pool][None, :]
            D = np.where(same, D, np.inf)
        # 块内逐个查询再按自己的日期收紧 (块内不同查询的截止日不同)
        for r, qi in enumerate(q_idx):
            allowed = ready_date[pool] <= query_date[qi]
            if exclude_self:
                allowed = allowed & (pool != qi)
            row = np.where(allowed, D[r], np.inf)
            finite = np.isfinite(row)
            cnt = int(finite.sum())
            if cnt == 0:
                continue
            take = min(k, cnt)
            cand = np.flatnonzero(finite)
            if cnt > take:
                sel = cand[np.argpartition(row[cand], take - 1)[:take]]
            else:
                sel = cand
            sel = sel[np.argsort(row[sel], kind="stable")]
            idx_out[qi, :take] = pool[sel]
            dist_out[qi, :take] = np.sqrt(row[sel])
    return idx_out, dist_out


def _point_in_time_group_prior(
    labels: np.ndarray,
    ready: np.ndarray,
    groups: np.ndarray,
    n_groups: int,
    query_date: np.ndarray,
) -> np.ndarray:
    """每个事件的「组内点时历史均值」先验。

    对事件 i, 取**同组**且 `ready <= query_date[i]` 的所有事件的标签均值。
    组内按 ready 排序后做前缀和 —— 每个查询只查一次前缀, O(n log n)。
    """
    n = labels.size
    out = np.full(n, np.nan)
    for g in range(n_groups):
        members = np.flatnonzero(groups == g)
        if members.size == 0:
            continue
        r_g = ready[members]
        order = np.argsort(r_g, kind="stable")
        sel = members[order]
        r_g = r_g[order]
        y = labels[sel]
        fin = np.isfinite(y)
        csum = np.cumsum(np.where(fin, y, 0.0))
        ccount = np.cumsum(fin.astype(np.int64))
        pos = np.searchsorted(r_g, query_date[members], side="right")
        last = np.clip(pos - 1, 0, None)
        cnt = np.where(pos > 0, ccount[last], 0)
        tot = np.where(pos > 0, csum[last], 0.0)
        out[members] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return out


def knn_conditionals(
    panel: pl.DataFrame,
    *,
    mode: str = "bucket",
    k: int = 50,
    ctx_weight: float = 1.0,
    label_col: str = "ex",
    min_support: int = 5,
) -> dict[str, np.ndarray]:
    """点时 kNN 的**原始条件统计** (还没做收缩)。

    拆成两步是为了让超参搜索便宜: 收缩只是 (cond, n_eff, prior) 的线性组合,
    不需要重跑 kNN。

    返回:
      cond   (n,) 加权条件均值 (未收缩)
      n_eff  (n,) Kish 有效样本量
      n_nb   (n,) 有效邻居数
      prior  (n,) 同组点时历史均值 (收缩先验)
    """
    shape_cols = [f"shape_{i}" for i in range(SHAPE_POINTS)]
    action_cols = [f"action_{i}" for i in range(ACTION_POINTS)]
    ctx_cols = [f"ctx_{nm}" for nm in CTX_NAMES]
    desc = np.nan_to_num(
        panel.select(shape_cols + action_cols + ctx_cols).to_numpy().astype(np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    if ctx_weight != 1.0:
        desc[:, len(shape_cols) + len(action_cols):] *= ctx_weight

    ready = panel["ready_date"].to_numpy().astype("datetime64[D]")
    qdate = panel["breakout_date"].to_numpy().astype("datetime64[D]")
    codes = _group_codes(panel, mode)
    n_groups = int(codes.max()) + 1 if codes.size else 0

    idx, dist = point_in_time_knn(desc, ready, qdate, k=k, group_codes=codes)

    labels = panel[label_col].to_numpy().astype(np.float64)
    prior = _point_in_time_group_prior(labels, ready, codes, n_groups, qdate)

    n = panel.height
    cond = np.full(n, np.nan)
    n_eff = np.zeros(n)
    n_nb = np.zeros(n, dtype=np.int64)

    for i in range(n):
        nb_all = idx[i]
        valid = nb_all >= 0
        nb = nb_all[valid]
        if nb.size == 0:
            continue
        d = dist[i][valid]
        ys = labels[nb]
        ok = np.isfinite(ys)
        if int(ok.sum()) < min_support:
            continue
        d, ys = d[ok], ys[ok]
        w = 1.0 / (d + 1e-9)
        wsum = w.sum()
        if wsum <= 0:
            continue
        cond[i] = float((w * ys).sum() / wsum)
        # Kish 有效样本量: (Σw)^2 / Σw²
        n_eff[i] = float(wsum ** 2 / (w ** 2).sum())
        n_nb[i] = int(ys.size)

    return {"cond": cond, "n_eff": n_eff, "n_nb": n_nb, "prior": prior}


def apply_shrink(stats: dict[str, np.ndarray], shrink: float) -> np.ndarray:
    """把条件均值向同组点时先验收缩。

        score = (n_eff · cond + shrink · prior) / (n_eff + shrink)

    shrink 越大越保守 (越接近组均值); 越小越信任邻居的局部信息。
    """
    cond = stats["cond"]
    n_eff = stats["n_eff"]
    prior = stats["prior"]
    p = np.where(np.isfinite(prior), prior, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (n_eff * np.nan_to_num(cond) + shrink * p) / (n_eff + shrink)
    return np.where(np.isfinite(cond), score, np.nan)


def retrieval_scores(
    panel: pl.DataFrame,
    *,
    mode: str = "bucket",
    k: int = 50,
    ctx_weight: float = 1.0,
    shrink: float = 20.0,
    label_col: str = "ex",
    min_support: int = 5,
) -> pl.DataFrame:
    """给事件面板加检索得分列。

    参数
    ----
    mode        邻域模式: global / bucket / regime
    k           邻居数
    ctx_weight  上下文段权重 (0 = 纯形状)
    shrink      贝叶斯收缩强度 (向**同组点时历史均值**收缩), 单位 = 虚拟样本数
    min_support 有效邻居数下限, 不足则不给分 (记 NaN)

    返回新增列: ret_score (收缩后) / ret_raw (未收缩) / ret_n (邻居数) / ret_prior (先验)
    """
    stats = knn_conditionals(panel, mode=mode, k=k, ctx_weight=ctx_weight,
                             label_col=label_col, min_support=min_support)
    score = apply_shrink(stats, shrink)
    return panel.with_columns([
        pl.Series("ret_score", score),
        pl.Series("ret_raw", stats["cond"]),
        pl.Series("ret_n", stats["n_nb"]),
        pl.Series("ret_prior", stats["prior"]),
    ])


# ──────────────────────────────────────────────────────────────────────────
# STUMPY: 原始价格片段检索 (人工复核用)
# ──────────────────────────────────────────────────────────────────────────

def stumpy_fragment_scan(
    query: np.ndarray,
    series: np.ndarray,
    *,
    top_k: int = 10,
) -> list[tuple[int, float]]:
    """在一条价格序列里找与 query 最相似的片段 (z 标准化欧氏距离)。

    用 STUMPY 的 mass (Mueen's SAX for Mass) 做子序列检索;
    返回 [(位置, 距离), ...], 距离越小越像。
    """
    import stumpy

    q = np.asarray(query, dtype=np.float64)
    s = np.asarray(series, dtype=np.float64)
    if s.size < q.size + 4 or q.size < 3:
        return []
    q = (q - q.mean()) / (q.std() + 1e-12)
    dist = np.asarray(stumpy.mass(q, s, normalize=True), dtype=np.float64)
    dist = np.maximum(dist, 0.0)
    take = min(top_k, dist.size)
    cand = np.argpartition(dist, take - 1)[:take] if dist.size > take else np.arange(dist.size)
    cand = cand[np.argsort(dist[cand])]
    return [(int(p), float(np.sqrt(dist[p]))) for p in cand[:top_k]]

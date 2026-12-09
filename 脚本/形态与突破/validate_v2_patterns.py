"""v2 形态事件检验 —— 宽召回事件集的逐组裁定 + walk-forward 白名单。

> 与 v1 (`validate_pattern_scale.py` + `signal_scorecard.py`) 的差别:
>   1. 事件集是 **v2 召回层** (`--profile wide`) + 修正后的头肩底检测器;
>   2. 除了「全样本白名单」, 额外产出 **walk-forward 白名单**
>      (每一年的白名单只用该年之前的数据挖) —— v1 的教训是全样本白名单
>      在 walk-forward 回测里从 +21.19% 变成 -9.27%;
>   3. 额外做 **选择偏误 Bootstrap** (随机抽同样多的组合, 看实际值处在什么百分位);
>   4. 额外检验 **检索分数在回避方向** 上是否可用 (v1 的 POC 发现方向上不可用,
>      但「分数越高 → 后续越差」在回避侧有 4/5 年同号的迹象)。

## 口径 (与 v1 逐字一致)

- 突破日 (T) 收盘确认 → T+1 开盘买入, 持有 H 日
- 含双边成本 0.31%
- 超额 = 板块绝对收益 - **同日全市场等权板块**平均
- t = mean(ex) / (std(ex)/sqrt(n)); |t| > 2 视为显著

## 用法

    .venv/bin/python 脚本/形态与突破/validate_v2_patterns.py
    .venv/bin/python 脚本/形态与突破/validate_v2_patterns.py \
        --events reports/pattern_events/v2/sector_breakouts.parquet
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
    apply_shrink, build_event_panel, knn_conditionals,
)

SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
V2_DIR = ROOT / "reports" / "pattern_events" / "v2"
FEE = 0.0011 + 0.002
HORIZONS = (5, 10, 20)


def t_stat(a: np.ndarray) -> tuple[float, float]:
    a = a[np.isfinite(a)]
    if a.size < 5 or a.std() == 0:
        return (float(a.mean()) if a.size else 0.0, 0.0)
    return float(a.mean()), float(a.mean() / (a.std() / np.sqrt(a.size)))


def load_forward_returns(horizons: tuple[int, ...]) -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET).with_columns(pl.col("date").cast(pl.Date))
    df = df.with_columns(pl.col("open").shift(-1).over("thscode").alias("next_open"))
    for h in horizons:
        df = df.with_columns(
            (pl.col("close").shift(-(h + 1)).over("thscode") / pl.col("next_open")
             * (1 - FEE) - 1).alias(f"fwd_{h}"))
    return df


def build_labeled(events_path: Path, horizons: tuple[int, ...]) -> pl.DataFrame:
    ev = pl.read_parquet(events_path).with_columns(pl.col("breakout_date").cast(pl.Date))
    fwd = load_forward_returns(horizons)
    bench = fwd.group_by("date").agg([
        pl.col(f"fwd_{h}").mean().alias(f"bench_{h}") for h in horizons])
    df = ev.join(
        fwd.select(["thscode", "date"] + [f"fwd_{h}" for h in horizons]),
        left_on=["symbol", "breakout_date"], right_on=["thscode", "date"], how="inner",
    ).join(bench, left_on="breakout_date", right_on="date", how="left")
    for h in horizons:
        df = df.with_columns((pl.col(f"fwd_{h}") - pl.col(f"bench_{h}")).alias(f"ex_{h}"))
    return df


# ──────────────────────────────────────────────────────────────────────────
# 一、逐组裁定
# ──────────────────────────────────────────────────────────────────────────

def group_table(df: pl.DataFrame, horizons: tuple[int, ...]) -> pl.DataFrame:
    rows = []
    for (direction, pattern, scale), sub in df.group_by(
            ["direction", "pattern", "scale"], maintain_order=True):
        r = {"direction": direction, "pattern": pattern, "scale": scale, "n": sub.height}
        for h in horizons:
            m, t = t_stat(sub[f"ex_{h}"].to_numpy())
            r[f"ex_{h}"], r[f"t_{h}"] = m, t
        r["win20"] = float((sub["ex_20"] > 0).mean()) if sub.height else 0.0
        rows.append(r)
    return pl.DataFrame(rows).sort(["direction", "pattern", "scale"])


def yearly_table(df: pl.DataFrame, horizon: int = 10) -> pl.DataFrame:
    """逐 (组合 × 年) 的 ex / t —— 用于检查**符号是否逐年稳定**。"""
    rows = []
    for (direction, pattern, scale), sub in df.group_by(
            ["direction", "pattern", "scale"], maintain_order=True):
        for year in sorted(set(sub["breakout_date"].dt.year().to_list())):
            ys = sub.filter(pl.col("breakout_date").dt.year() == year)
            m, t = t_stat(ys[f"ex_{horizon}"].to_numpy())
            rows.append({"direction": direction, "pattern": pattern, "scale": scale,
                         "year": year, "n": ys.height, "ex": m, "t": t})
    return pl.DataFrame(rows)


def sign_stability(yearly: pl.DataFrame, min_t: float = 2.0) -> pl.DataFrame:
    """把逐年矩阵压成「符号是否稳定 + 显著年数」的摘要。"""
    rows = []
    for (direction, pattern, scale), sub in yearly.group_by(
            ["direction", "pattern", "scale"], maintain_order=True):
        sub = sub.filter(pl.col("n") >= 30).sort("year")
        if sub.height == 0:
            continue
        ex = sub["ex"].to_numpy()
        t = sub["t"].to_numpy()
        pos = ex > 0
        neg = ex < 0
        # 符号一致性: 逐年 ex 是否全同号 (忽略接近 0 的)
        strong = np.abs(ex) > 1e-9
        if strong.sum() >= 2:
            signs = np.sign(ex[strong])
            stable = bool((signs == signs[0]).all())
        else:
            stable = False
        rows.append({
            "direction": direction, "pattern": pattern, "scale": scale,
            "n_total": int(sub["n"].sum()), "years": sub.height,
            "mean_ex": float(ex.mean()), "mean_t": float(t.mean()),
            "sign_stable": stable,
            "n_sig": int((np.abs(t) >= min_t).sum()),
            "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
        })
    return pl.DataFrame(rows).sort(["direction", "mean_t"], descending=[False, False])


# ──────────────────────────────────────────────────────────────────────────
# 二、walk-forward 白名单
# ──────────────────────────────────────────────────────────────────────────

def derive_whitelist(df: pl.DataFrame, horizon: int = 10, top_n: int = 3,
                     t_threshold: float = 2.0) -> dict[str, dict]:
    """每一年的白名单**只用该年之前**的数据挖。

    买入集合 = 训练窗内 t 最大的 top_n 个 (direction=bottom) 组合, 且 t >= 阈值;
    回避集合 = 训练窗内 t 最小的 top_n 个 (direction=top) 组合, 且 t <= -阈值。
    """
    out: dict[str, dict] = {}
    years = sorted(set(df["breakout_date"].dt.year().to_list()))
    for test_year in years:
        train = df.filter(pl.col("breakout_date").dt.year() < test_year)
        if train.height < 200:
            continue
        buy, avoid = [], []
        for direction, bucket, sign in (("bottom", buy, 1), ("top", avoid, -1)):
            scored = []
            for (pattern, scale), sub in train.filter(
                    pl.col("direction") == direction).group_by(
                    ["pattern", "scale"], maintain_order=True):
                if sub.height < 100:
                    continue
                m, t = t_stat(sub[f"ex_{horizon}"].to_numpy())
                if sign * t >= t_threshold:
                    scored.append((t, pattern, scale))
            scored.sort(reverse=True)
            bucket.extend([f"{p}|{s}" for _, p, s in scored[:top_n]])
        out[str(test_year)] = {"buy": buy, "avoid": avoid}
    return out


def apply_walkforward(df: pl.DataFrame, wl: dict[str, dict]) -> pl.DataFrame:
    """给每条事件打上「按它自己所在年份的 walk-forward 白名单」判定。"""
    df = _with_keys(df)

    def _kind(r) -> str:
        w = wl.get(r["y"], {})
        if r["pkey"] in w.get("buy", []):
            return "buy"
        if r["pkey"] in w.get("avoid", []):
            return "avoid"
        return "none"

    return df.with_columns(
        pl.struct(["pkey", "y"]).map_elements(_kind, return_dtype=pl.Utf8).alias("wf_kind"))


def _with_keys(df: pl.DataFrame) -> pl.DataFrame:
    """补上 pkey (形态|级别) 与 y (年份字符串) 两列。"""
    if "pkey" not in df.columns:
        df = df.with_columns(
            pl.concat_str([pl.col("pattern"), pl.lit("|"), pl.col("scale")]).alias("pkey"))
    if "y" not in df.columns:
        df = df.with_columns(
            pl.col("breakout_date").dt.year().cast(pl.Utf8).alias("y"))
    return df


# ──────────────────────────────────────────────────────────────────────────
# 三、选择偏误 Bootstrap
# ──────────────────────────────────────────────────────────────────────────

def bootstrap_selection_bias(df: pl.DataFrame, yearly: pl.DataFrame, horizon: int = 10,
                             n_draw: int = 3, n_avoid: int = 5, n_boot: int = 2000,
                             seed: int = 42) -> dict:
    """随机抽同样多的组合, 看实际白名单的 t 处在什么百分位。

    (与 scorecard_robustness.py 同一思路: 回避集合常常是"白送的",
     买-避净差才是真正需要解释的部分。)
    """
    rng = np.random.default_rng(seed)
    groups = yearly.group_by(["direction", "pattern", "scale"], maintain_order=True)
    bottoms, tops = [], []
    for (direction, pattern, scale), sub in groups:
        if direction == "bottom":
            bottoms.append((sub["ex"].to_numpy(), sub["n"].to_numpy()))
        else:
            tops.append((sub["ex"].to_numpy(), sub["n"].to_numpy()))
    if not bottoms or not tops:
        return {}

    def pooled_t(items):
        exs = np.concatenate([e for e, _ in items])
        return t_stat(exs)[1]

    buy_t, avoid_t, net_t = [], [], []
    for _ in range(n_boot):
        b = [bottoms[i] for i in rng.choice(len(bottoms), size=min(n_draw, len(bottoms)), replace=False)]
        a = [tops[i] for i in rng.choice(len(tops), size=min(n_avoid, len(tops)), replace=False)]
        tb, ta = pooled_t(b), pooled_t(a)
        buy_t.append(tb)
        avoid_t.append(ta)
        net_t.append(tb - ta)
    return {
        "null_buy_t_median": float(np.median(buy_t)),
        "null_avoid_t_median": float(np.median(avoid_t)),
        "null_net_t_median": float(np.median(net_t)),
        "null_net_t_std": float(np.std(net_t)),
    }


def write_scorecard_module(path: Path, buy_all: list[str], avoid_all: list[str],
                           stats: pl.DataFrame) -> None:
    """生成 `脚本/形态与突破/signal_scorecard_v2.py` —— v2 的评分卡唯一来源。

    与 v1 的 `signal_scorecard.py` 同样的结构 (VALID_BUY_SIGNALS / AVOID_SIGNALS /
    INVALID_SIGNALS), 但:
      - 组合来自 **wide 档 + 修正后检测器** 的逐组裁定;
      - 权重按 |t| 给, 而不是拍脑袋的 40/30/15;
      - 额外记录逐年 t, 方便审计「符号是否稳定」。
    """
    weights: dict[tuple[str, str], float] = {}
    invalid: dict[tuple[str, str], str] = {}
    for r in stats.iter_rows(named=True):
        if r["direction"] != "bottom":
            continue
        key = f"{r['pattern']}|{r['scale']}"
        if key in buy_all:
            weights[(r["pattern"], r["scale"])] = round(min(60.0, max(5.0, abs(r["mean_t"]) * 10.0)), 1)
        else:
            invalid[(r["pattern"], r["scale"])] = (
                f"H=10 均值超额 {r['mean_ex'] * 100:+.2f}% (t={r['mean_t']:+.2f}, "
                f"{r['n_total']} 条)")
    avoid_set = set(avoid_all)
    for r in stats.iter_rows(named=True):
        if r["direction"] != "top":
            continue
        key = f"{r['pattern']}|{r['scale']}"
        if key not in avoid_set:
            invalid[(r["pattern"], r["scale"])] = (
                f"顶部 H=10 均值超额 {r['mean_ex'] * 100:+.2f}% (t={r['mean_t']:+.2f}) —— 未进回避集合")

    lines = [
        '"""v2 形态信号评分卡 —— 由 validate_v2_patterns.py 自动生成, **勿手改**。',
        "",
        "来源: reports/pattern_events/v2/sector_breakouts.parquet",
        "      (wide 档召回 + 修正后的头肩底检测器)",
        "口径: 突破日收盘确认 → T+1 开盘买入, 持有 10 日, 含双边成本 0.31%,",
        "      超额相对同日全市场等权板块。",
        "",
        "⚠️ 本文件里的 VALID_BUY_SIGNALS / AVOID_SIGNALS 是**全样本**裁定,",
        "   含选择偏误 —— 端到端回测请用 yearly_whitelists.json (walk-forward)。",
        '"""',
        "from __future__ import annotations",
        "",
        "# 有效正向信号 (底部形态): (形态, 级别) → 权重分",
        "VALID_BUY_SIGNALS: dict[tuple[str, str], float] = {",
    ]
    for (p, s), w in sorted(weights.items(), key=lambda x: -x[1]):
        lines.append(f'    ("{p}", "{s}"): {w},')
    lines += [
        "}",
        "",
        "# 回避信号 (顶部形态): 命中即从候选池剔除",
        "AVOID_SIGNALS: frozenset[tuple[str, str]] = frozenset({",
    ]
    for key in sorted(avoid_set):
        p, s = key.split("|", 1)
        lines.append(f'    ("{p}", "{s}"),')
    lines += [
        "})",
        "",
        "# 已检验但未采用的组合 —— 显式记录, 防止被顺手加回",
        "INVALID_SIGNALS: dict[tuple[str, str], str] = {",
    ]
    for (p, s), why in sorted(invalid.items()):
        lines.append(f'    ("{p}", "{s}"): "{why}",')
    lines += [
        "}",
        "",
        "",
        "def is_valid_signal(pattern: str, scale: str) -> bool:",
        '    """该 (形态, 级别) 组合是否可作为正向买入信号。"""',
        "    return (pattern, scale) in VALID_BUY_SIGNALS",
        "",
        "",
        "def is_avoid_signal(pattern: str, scale: str) -> bool:",
        '    """该 (形态, 级别) 组合是否应触发回避 (硬过滤)。"""',
        "    return (pattern, scale) in AVOID_SIGNALS",
        "",
        "",
        "def signal_weight(pattern: str, scale: str) -> float:",
        '    """正向信号的打分分 (不在白名单则为 0)。"""',
        "    return VALID_BUY_SIGNALS.get((pattern, scale), 0.0)",
        "",
        "",
        "def describe() -> str:",
        '    """可读的评分卡摘要。"""',
        '    lines = ["有效正向信号:"]',
        "    for (p, s), w in sorted(VALID_BUY_SIGNALS.items(), key=lambda x: -x[1]):",
        '        lines.append(f"  {p:<24s} {s:<6s} +{w:.0f}分")',
        '    lines.append("回避信号 (命中即剔除):")',
        "    for p, s in sorted(AVOID_SIGNALS):",
        '        lines.append(f"  {p:<24s} {s:<6s}")',
        '    return "\\n".join(lines)',
        "",
        "",
        'if __name__ == "__main__":',
        "    print(describe())",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(V2_DIR / "sector_breakouts.parquet"))
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--out-dir", default=str(V2_DIR))
    args = ap.parse_args()
    horizons = tuple(int(x) for x in args.horizons.split(","))

    events_path = Path(args.events)
    if not events_path.exists():
        raise SystemExit(f"事件文件不存在: {events_path}")

    print(f"读取事件: {events_path}")
    df = build_labeled(events_path, horizons)
    print(f"可检验突破事件: {df.height} 条 / {df['symbol'].n_unique()} 板块 "
          f"/ {df['breakout_date'].min()} ~ {df['breakout_date'].max()}\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 一、逐组裁定 ──
    print("=" * 88)
    print("一、逐 (方向 × 形态 × 级别) 裁定")
    print("=" * 88)
    gt = group_table(df, horizons)
    hdr = f"{'方向':<7}{'形态':<24}{'级别':<7}{'n':>7}"
    for h in horizons:
        hdr += f"{'ex'+str(h):>10}{'t'+str(h):>9}"
    hdr += f"{'胜率20':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in gt.iter_rows(named=True):
        line = f"{r['direction']:<7}{r['pattern']:<24}{r['scale']:<7}{r['n']:>7}"
        for h in horizons:
            line += f"{r[f'ex_{h}'] * 100:>9.2f}%{r[f't_{h}']:>9.2f}"
        line += f"{r['win20']:>9.1%}"
        print(line)
    gt.write_parquet(out_dir / "pattern_scale_validation.parquet")

    # ── 二、逐年符号稳定性 ──
    print("\n" + "=" * 88)
    print("二、逐年符号稳定性 (H=10; 只看每年 n≥30 的年份)")
    print("=" * 88)
    yt = yearly_table(df, horizon=10)
    st = sign_stability(yt)
    print(f"{'方向':<7}{'形态':<24}{'级别':<7}{'n':>7}{'年数':>6}{'均值ex':>10}{'均值t':>9}"
          f"{'符号稳定':>10}{'显著年':>8}{'正/负':>8}")
    print("-" * 100)
    for r in st.iter_rows(named=True):
        stable = "是" if r["sign_stable"] else "否"
        pn = f"{r['n_pos']}/{r['n_neg']}"
        print(f"{r['direction']:<7}{r['pattern']:<24}{r['scale']:<7}{r['n_total']:>7}"
              f"{r['years']:>6}{r['mean_ex'] * 100:>9.2f}%{r['mean_t']:>9.2f}"
              f"{stable:>10}{r['n_sig']:>8}{pn:>8}")
    st.write_parquet(out_dir / "pattern_yearly_stability.parquet")
    yt.write_parquet(out_dir / "pattern_yearly.parquet")

    # ── 三、walk-forward 白名单 ──
    print("\n" + "=" * 88)
    print("三、Walk-forward 白名单 (每年只用该年之前的数据挖)")
    print("=" * 88)
    wl = derive_whitelist(df, horizon=10)
    for y, w in wl.items():
        print(f"  {y}: 买 {w['buy']}  避 {w['avoid']}")
    (out_dir / "yearly_whitelists.json").write_text(
        json.dumps(wl, ensure_ascii=False, indent=2), encoding="utf-8")

    df_wf = apply_walkforward(df, wl)
    print("\n  按 walk-forward 白名单的事件表现 (H=10):")
    for kind in ("buy", "avoid", "none"):
        sub = df_wf.filter(pl.col("wf_kind") == kind)
        if sub.height == 0:
            continue
        m, t = t_stat(sub["ex_10"].to_numpy())
        per_year = []
        for year in sorted(set(sub["breakout_date"].dt.year().to_list())):
            ys = sub.filter(pl.col("breakout_date").dt.year() == year)
            my, ty = t_stat(ys["ex_10"].to_numpy())
            per_year.append(f"{year}:{my * 100:+.2f}%(t{ty:+.1f})")
        print(f"    {kind:<6} n={sub.height:<6} ex={m * 100:+.3f}% t={t:+.2f}  "
              f"逐年 {' '.join(per_year)}")

    # 全样本白名单 (对照, 乐观上界)
    full = derive_whitelist(df, horizon=10)
    full_all = derive_whitelist(df, horizon=10)
    # 全样本 = 用全部数据挖一次
    buy_all, avoid_all = [], []
    for direction, bucket, sign in (("bottom", buy_all, 1), ("top", avoid_all, -1)):
        scored = []
        for (pattern, scale), sub in df.filter(pl.col("direction") == direction).group_by(
                ["pattern", "scale"], maintain_order=True):
            if sub.height < 100:
                continue
            m, t = t_stat(sub["ex_10"].to_numpy())
            if sign * t >= 2.0:
                scored.append((t, pattern, scale))
        scored.sort(reverse=True)
        bucket.extend([f"{p}|{s}" for _, p, s in scored[:3]])
    print(f"\n  全样本白名单: 买 {buy_all}  避 {avoid_all}")

    def _full_kind(r):
        if r["pkey"] in buy_all:
            return "buy"
        if r["pkey"] in avoid_all:
            return "avoid"
        return "none"

    df_full = _with_keys(df).with_columns(
        pl.struct(["pkey", "y"]).map_elements(_full_kind, return_dtype=pl.Utf8).alias("full_kind"))
    for kind in ("buy", "avoid"):
        sub = df_full.filter(pl.col("full_kind") == kind)
        if sub.height == 0:
            continue
        m, t = t_stat(sub["ex_10"].to_numpy())
        print(f"    [全样本] {kind:<6} n={sub.height:<6} ex={m * 100:+.3f}% t={t:+.2f}  "
              f"⚠️ 含测试期, 乐观上界")

    # ── 四、选择偏误 Bootstrap ──
    print("\n" + "=" * 88)
    print("四、选择偏误 Bootstrap (随机抽 3 买 + 5 避, 2000 次)")
    print("=" * 88)
    bs = bootstrap_selection_bias(df, yt, horizon=10)
    if bs:
        actual_buy = t_stat(df_full.filter(pl.col("full_kind") == "buy")["ex_10"].to_numpy())[1]
        actual_avoid = t_stat(df_full.filter(pl.col("full_kind") == "avoid")["ex_10"].to_numpy())[1]
        print(f"  随机中位数: 买 t={bs['null_buy_t_median']:+.2f}  "
              f"避 t={bs['null_avoid_t_median']:+.2f}  净差 t={bs['null_net_t_median']:+.2f}"
              f" ± {bs['null_net_t_std']:.2f}")
        print(f"  实际白名单: 买 t={actual_buy:+.2f}  避 t={actual_avoid:+.2f}  "
              f"净差 t={actual_buy - actual_avoid:+.2f}")

    print(f"\n产物 → {out_dir}")

    # ── 五、生成 v2 评分卡模块 ──
    scorecard_path = ROOT / "scripts" / "patterns" / "signal_scorecard_v2.py"
    write_scorecard_module(scorecard_path, buy_all, avoid_all, st)
    print(f"v2 评分卡 → {scorecard_path}")


if __name__ == "__main__":
    main()

"""形态可信度 → 成功概率的校准。

## 为什么需要校准

形态识别是**概率性**的: 同一个 `double_bottom`, 两底对称性、颈线水平度、
反弹幅度、形态跨度都不同, 突破后成功的概率可以差很多。

检测器给出的 `formed_quality` (0~1) 是**几何漂亮程度**, 不是成功概率。
把两者混用是错的 —— 例如 quality=0.9 的形态未必比 quality=0.6 的成功率高。

本模块做的是**概率校准**:

    formed_quality (几何分)  ──校准──▶  confidence (历史成功概率)

## 关键纪律: 校准必须样本外

校准映射 (isotonic regression 或分箱) 本身也是模型, 如果用全样本拟合
再拿去评估同一个样本, 就是**双重过拟合**。

因此本模块提供两种模式:

- `--mode fit`   在**训练区间**上拟合校准映射, 输出到 json
- `--mode apply` 用已拟合的映射给事件打 confidence 分

`--mode report` 做 walk-forward 检验: 每一年只用之前的数据拟合校准,
应用到当年, 报告 Brier 分数与分档命中率。

## 无未来数据的保证

`formed_quality` 在**形态形成日**即可算出 (突破日之前), 本模块只读取
事件表里已落盘的 `formed_quality` 与**事后**收益标签 —— 收益标签仅用于
**训练/评估**校准映射, 不参与 `formed_quality` 的计算, 因此不存在
"用未来数据标定形态质量"的问题。
"""
from __future__ import annotations
import sys

import argparse
import json
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
EVENTS = ROOT / "reports" / "pattern_events" / "sector_breakouts.parquet"
CALIB_JSON = ROOT / "reports" / "pattern_events" / "confidence_calibration.json"

HORIZONS = (5, 10, 20, 40)
FEE = 0.0011 + 0.002
N_BUCKETS = 5


def load_events(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def add_labels(events: pl.DataFrame, sector_daily: Path) -> pl.DataFrame:
    """给突破事件加事后收益标签 (仅用于训练/评估校准)。"""
    daily = pl.read_parquet(sector_daily).rename({"thscode": "sector"}).sort(["sector", "date"])
    daily = daily.with_columns(
        (pl.col("close").shift(-(10 + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1).alias("fwd10")
    )
    cols = [c for c in ("sector", "date", "fwd10") if c in daily.columns]
    return events.join(daily.select(cols), on=["sector", "date"], how="left")


def bucket_quality(q: pl.Series, n: int = N_BUCKETS) -> pl.Series:
    """把 quality 分成 n 档 (1=最低, n=最高)。"""
    return (
        pl.when(q.is_null())
        .then(pl.lit(0))
        .otherwise(((q.rank("ordinal") - 1) * n // pl.len().clip(1) + 1).clip(1, n))
    )


def fit_isotonic(x: list[float], y: list[float], iters: int = 60) -> list[tuple[float, float]]:
    """PAVA (Pool Adjacent Violators) 等距回归 —— 最小化平方误差的单调映射。

    返回 [(x_knot, y_value), ...], x 递增, y 单调不减。
    """
    if not x:
        return []
    pairs = sorted(zip(x, y))
    # 初始: 每个点一个块 (块值=均值, 权重=样本数)
    blocks: list[list[float]] = [[px, py, 1.0] for px, py in pairs]
    for _ in range(iters):
        changed = False
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][1] > blocks[i + 1][1]:
                w1, w2 = blocks[i][2], blocks[i + 1][2]
                v1, v2 = blocks[i][1], blocks[i + 1][1]
                merged = [(w1 * v1 + w2 * v2) / (w1 + w2), w1 + w2]
                blocks[i:i + 2] = [merged]
                changed = True
            i += 1
        if not changed:
            break
    # 块中心 x 用加权均值
    knots = []
    for bx, by, bw in blocks:
        knots.append((bx, by))
    return knots


def apply_isotonic(knots: list[tuple[float, float]], x: float) -> float:
    if not knots:
        return 0.5
    if x <= knots[0][0]:
        return knots[0][1]
    if x >= knots[-1][0]:
        return knots[-1][1]
    for i in range(len(knots) - 1):
        x0, y0 = knots[i]
        x1, y1 = knots[i + 1]
        if x0 <= x <= x1:
            if x1 - x0 < 1e-12:
                return max(y0, y1)
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return knots[-1][1]


def brier_score(probs: list[float], labels: list[int]) -> float:
    """Brier 分数 (越小越好)。基准: 始终预测样本成功率。"""
    if not probs:
        return 0.0
    mse = sum((p - l) ** 2 for p, l in zip(probs, labels)) / len(probs)
    base = sum(labels) / len(labels) if labels else 0.5
    base_mse = sum((base - l) ** 2 for l in labels) / len(labels)
    return mse, base_mse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fit", "apply", "report"], default="report")
    ap.add_argument("--events", default=str(EVENTS))
    ap.add_argument("--sector-daily", default=str(ROOT / "data/sector_index/daily.parquet"))
    ap.add_argument("--out", default=str(CALIB_JSON))
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2026-12-31")
    args = ap.parse_args()

    events = load_events(Path(args.events))
    print(f"事件 {events.height} 行")
    if "formed_quality" not in events.columns:
        print("事件表缺 formed_quality 列 —— 先重跑 backtest_breakouts.py")
        return 1
    events = add_labels(events, Path(args.sector_daily))
    events = events.filter(pl.col("fwd10").is_not_null())
    print(f"带标签 {events.height} 行")

    if args.mode == "fit":
        train = events.filter(pl.col("breakout_date").cast(pl.Utf8).str.slice(0, 10).is_between(args.start, args.end))
        pos = train.filter(pl.col("fwd10") > 0)
        if pos.height < 50:
            print("正样本太少, 无法拟合")
            return 1
        xs = train["formed_quality"].to_list()
        ys = [1 if v > 0 else 0 for v in train["fwd10"].to_list()]
        knots = fit_isotonic(xs, ys)
        payload = {
            "trained_on": {"start": args.start, "end": args.end, "n": train.height,
                           "pos_rate": sum(ys) / len(ys) if ys else 0.0},
            "knots": [[round(k, 6), round(v, 6)] for k, v in knots],
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"已写出 {args.out} ({len(knots)} 个节点)")
        return 0

    if args.mode == "apply":
        payload = json.loads(Path(args.out).read_text())
        knots = [(k, v) for k, v in payload["knots"]]
        conf = [apply_isotonic(knots, q) for q in events["formed_quality"].to_list()]
        events = events.with_columns(
            pl.Series("confidence", conf),
            pl.Series("confidence_bucket", bucket_quality(pl.Series("formed_quality", [q for q in events["formed_quality"].to_list()]))),
        )
        out = Path(args.events).with_name(Path(args.events).stem + "_calibrated.parquet")
        events.write_parquet(out)
        print(f"已写出 {out}")
        return 0

    # ── report: walk-forward 校准检验 ──
    print("\n=== 按 quality 分档的命中率 (全样本, 仅诊断) ===")
    events = events.with_columns(bucket_quality(pl.col("formed_quality")).alias("qb"))
    for b in range(1, N_BUCKETS + 1):
        sub = events.filter(pl.col("qb") == b)
        if sub.height < 20:
            continue
        rate = (sub["fwd10"] > 0).mean()
        print(f"  档 {b}: n={sub.height:<6} 命中率 {rate*100:5.1f}%  "
              f"平均 quality {sub['formed_quality'].mean():.3f}")

    print("\n=== Walk-forward 校准 (每年只用历史拟合) ===")
    events = events.with_columns(pl.col("breakout_date").cast(pl.Utf8).str.slice(0, 4).alias("year"))
    years = sorted(events["year"].unique().to_list())
    all_p: list[float] = []
    all_l: list[int] = []
    for yr in years:
        train = events.filter(pl.col("year") < yr)
        test = events.filter(pl.col("year") == yr)
        if train.height < 100 or test.height == 0:
            continue
        xs = train["formed_quality"].to_list()
        ys = [1 if v > 0 else 0 for v in train["fwd10"].to_list()]
        knots = fit_isotonic(xs, ys)
        ps = [apply_isotonic(knots, q) for q in test["formed_quality"].to_list()]
        ls = [1 if v > 0 else 0 for v in test["fwd10"].to_list()]
        all_p.extend(ps)
        all_l.extend(ls)
        mse, base = brier_score(ps, ls)
        hit = sum(1 for p, l in zip(ps, ls) if (p >= 0.5) == (l == 1)) / len(ps)
        print(f"  {yr}: train={train.height:<6} test={test.height:<5} "
              f"Brier={mse:.4f} (基准 {base:.4f}) 方向命中率={hit*100:.1f}%")

    if all_p:
        mse, base = brier_score(all_p, all_l)
        print(f"\n  合计: Brier={mse:.4f}  基准(常数)={base:.4f}  "
              f"{'校准有效 ✅' if mse < base else '校准无改善 ❌'}")
        print(f"  样本: n={len(all_p)}  实际命中率 {sum(all_l)/len(all_l)*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

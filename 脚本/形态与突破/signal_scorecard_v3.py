"""基于全量扫描 (71,753 事件) 重建的形态评分卡 (v3)。

## 为什么要有 v3

v1 (`signal_scorecard.py`) 的白名单是**结果反推**的:
- `double_bottom minor` 权重 30 > `double_bottom major` 权重 15,
  但 t 值是 minor +2.61 vs major +11.57 —— 权重与可靠性相反
- 白名单只覆盖 3 个 (形态 × 级别), 其余 14 个组合要么没测要么被显式判为无效

v3 基于**全量扫描** (16 形态 / 71,753 事件 / 2022-09~2026-12) 重算,
并按**大盘状态**分层 —— 因为已验证底部形态只在 S3 准备反弹有效。

## 口径

- 事件表: `reports/pattern_events/sector_breakouts_v2.parquet` (去重后)
- 收益: 板块指数自身 H=10 日收益 (T+1 开盘买入, T+11 收盘卖出, 扣 0.31% 成本)
- ⚠️ 这是**绝对收益**, 不是相对基准 —— 板块本身可能因大盘整体上涨而涨。
  相对口径需要另算 (见 regime_conditional.py)。

## 使用纪律

权重来自**历史收益** → 用它做回测是选择偏差。
本模块只用于:
1. 生成候选信号 (策略层用)
2. 作为"哪些形态值得信"的参考

**任何基于它的回测结论都必须用 walk-forward 验证**。
"""
from __future__ import annotations
import sys

from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
EVENTS = ROOT / "reports" / "pattern_events" / "sector_breakouts_v2.parquet"
REGIME = ROOT / "reports" / "market_regime" / "regime_daily.csv"

HORIZON = 10
FEE = 0.0011 + 0.002

# 形态中文名 (与 detectors/base.py NAMES 一致)
PATTERN_CN = {
    "double_bottom": "双底", "double_top": "双顶",
    "triple_bottom": "三尊底", "triple_top": "三重顶",
    "head_shoulder_bottom": "头肩底", "inverse_head_shoulders": "倒头肩",
    "cup_handle": "杯状带柄",
    "rounding_bottom": "圆弧底", "rounding_top": "圆弧顶",
    "latent_bottom": "潜伏底",
    "v_reversal": "V形反转", "inverted_v_reversal": "倒V形反转",
    "ascending_triangle": "上升三角形", "descending_triangle": "下降三角形",
    "rising_wedge": "上升楔形", "falling_wedge": "下降楔形",
}
SCALE_CN = {"minor": "小形态", "major": "中形态", "grand": "大形态"}


def load_scored_events() -> pl.DataFrame:
    """加载事件 + 板块收益 + 大盘状态。"""
    ev = pl.read_parquet(EVENTS)
    daily = pl.read_parquet(ROOT / "data/sector_index/daily.parquet").rename({"thscode": "symbol"})
    daily = daily.sort(["symbol", "date"]).with_columns(
        (pl.col("close").shift(-(HORIZON + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1)
        .alias("fwd")
    )
    ev = ev.join(daily.select(["symbol", "date", "fwd"]),
                 left_on=["symbol", "breakout_date"], right_on=["symbol", "date"], how="left")
    reg = pl.read_csv(REGIME).select(pl.col("date").alias("breakout_date"), pl.col("state"))
    reg = reg.with_columns(pl.col("breakout_date").str.to_date(strict=False))
    ev = ev.join(reg, on="breakout_date", how="left")
    return ev.with_columns(pl.col("state").str.slice(0, 2).alias("st"))


def _t_stat(ex: pl.Series) -> float:
    if len(ex) < 10 or not ex.std():
        return 0.0
    return float(ex.mean() / (ex.std() / len(ex) ** 0.5))


def compute() -> tuple[dict, dict, dict]:
    """返回 (VALID_BUY_SIGNALS, AVOID_SIGNALS, STATS)。"""
    ev = load_scored_events()
    stats: dict[tuple[str, str], dict] = {}
    for (pattern, scale), g in ev.group_by(["pattern", "scale"]):
        allx = g["fwd"].drop_nulls()
        s3 = g.filter(pl.col("st") == "S3")["fwd"].drop_nulls()
        key = (pattern, scale)
        stats[key] = {
            "pattern_cn": PATTERN_CN.get(pattern, pattern),
            "scale_cn": SCALE_CN.get(scale, scale),
            "direction": g["direction"][0] if g.height else "",
            "n": g.height,
            "n_s3": len(s3),
            "mean_all": float(allx.mean()) if len(allx) else 0.0,
            "t_all": _t_stat(allx),
            "mean_s3": float(s3.mean()) if len(s3) else 0.0,
            "t_s3": _t_stat(s3),
            "win_s3": float((s3 > 0).mean()) if len(s3) else 0.0,
        }

    # ── 买点白名单 ──
    # 判据 (按可靠性, 不是按收益最大化):
    #   1. 方向是 bottom
    #   2. S3 下 t >= 2 (统计显著)
    #   3. 样本量 >= 100
    # 权重 = S3 平均收益 (百分比), 乘以 t 的置信度 (t/3 截断到 1)
    valid: dict[tuple[str, str], float] = {}
    avoid: set[tuple[str, str]] = set()
    for key, st in stats.items():
        if st["n_s3"] < 100:
            continue
        if st["direction"] == "bottom":
            if st["t_s3"] >= 2.0:
                conf = min(st["t_s3"] / 3.0, 1.0)
                valid[key] = round(st["mean_s3"] * 100 * conf, 2)
        else:
            # 顶部形态: 在 S3 下应该给出**负**收益 (板块要跌)
            if st["t_s3"] <= -2.0:
                avoid.add(key)
    return valid, avoid, stats


VALID_BUY_SIGNALS, AVOID_SIGNALS, STATS = compute()


def is_valid_signal(pattern: str, scale: str) -> bool:
    return (pattern, scale) in VALID_BUY_SIGNALS


def is_avoid_signal(pattern: str, scale: str) -> bool:
    return (pattern, scale) in AVOID_SIGNALS


def weight_for(pattern: str, scale: str) -> float:
    return VALID_BUY_SIGNALS.get((pattern, scale), 0.0)


if __name__ == "__main__":
    v, a, s = VALID_BUY_SIGNALS, AVOID_SIGNALS, STATS
    print(f"买点白名单 {len(v)} 个, 回避 {len(a)} 个\n")
    print("%-22s %-8s %7s %7s %10s %8s %10s %8s" % (
        "形态", "级别", "n", "n_S3", "S3平均%", "S3_t", "全样本t", "胜率%"))
    for key in sorted(s, key=lambda k: -s[k]["n"]):
        st = s[key]
        print("%-22s %-8s %7d %7d %+10.3f %+8.2f %+10.2f %7.1f%s" % (
            st["pattern_cn"], st["scale_cn"], st["n"], st["n_s3"],
            st["mean_s3"] * 100, st["t_s3"], st["t_all"], st["win_s3"] * 100,
            "  ←买点" if key in v else ("  ←回避" if key in a else "")))

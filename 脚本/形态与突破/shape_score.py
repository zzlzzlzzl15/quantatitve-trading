"""形态打分模块 —— 把形态事件转成 0~100 的**连续分数**, 用分数控制仓位。

## 为什么是连续分数而不是 (形态×级别) 白名单

白名单路线 (见 `signal_scorecard.py`) 的问题已被
`scorecard_robustness.py` / `walkforward_scorecard.py` 量化:
- 17 个 (形态×级别) 组合里只有 **1 个** 符号逐年稳定
- 白名单从全样本挖 → walk-forward 回测从 **+21.19% 掉到 -9.27%**
- 逐组合 t 值的选择偏误极大 (bootstrap 显示随机抽同等数量的组合
  也能得到 t≈-5.7 的"回避集")

连续分数把信息**聚合**起来, 避开了"挑类别"的多重检验陷阱。

## 分数预测的是什么: **波动率**, 不是方向

这是本模块最重要的实证结论 (见 `shape_score_probe.py` 的原始输出):

**分数 vs 未来 10 日波动率** (Spearman IC, 逐年, 市值中性化无关):

| 方向 | 分数 | 2022 | 2023 | 2024 | 2025 | 2026 | 稳定性 |
|---|---|---:|---:|---:|---:|---:|---|
| bottom | composite | +0.376 | +0.300 | -0.030 | +0.264 | +0.289 | 4/5 为正 |
| top | height_pct | +0.427 | +0.214 | +0.049 | +0.169 | +0.159 | **5/5 为正** |
| bottom | height_pct | +0.191 | +0.334 | +0.042 | +0.269 | +0.250 | **5/5 为正** |

→ **形态越"标准" (质量高 / 放量 / 颈线高 / 确认充分), 后续波动越大。**

而**分数 vs 超额收益** (方向预测) 则极不稳定:
- 固定 composite 分数逐年 Q5-Q1 价差: -1.34% / -0.66% / +0.63% / -0.64% / +0.41% (符号翻号)
- walk-forward 选分的测试年 IC 均值 = **-0.0001** (等于随机)

## 因此正确的用法: **等风险仓位**, 不是赌方向

既然分数稳定地预测波动率, 那就用它把**每个仓位的风险调平**:
    权重_i ∝ 1 / 预测波动率_i
高分 (高波动) 的形态 → 小仓位; 低分 (低波动) 的形态 → 大仓位。

这样做的三个好处:
1. **不需要方向预测成立** —— 只要求"分数→波动率"这个关系稳 (它稳)。
2. 组合层面的波动率下降 → 夏普提升。
3. 天然契合小资金 (10w) 的分散需求。

## 预测波动率的点时正确性

`预测波动率 = 分数分位 → 未来波动率` 的映射表**只用历史数据拟合**
(`fit_vol_lookup`), 拟合窗口严格早于应用窗口, 不含未来信息。

用法:
  from quantlab.patterns.shape_score import add_shape_scores, fit_vol_lookup, predict_vol
  df = add_shape_scores(events)
  lut = fit_vol_lookup(df[df.breakout_date < cutoff])   # 只用训练窗
  vol = predict_vol(df, lut)                              # 应用到测试窗
"""
from __future__ import annotations
import sys

import math
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
# 打分用的四个形态几何特征 (全部是突破日当时可知的点时特征)
SHAPE_SCORE_FEATURES = ["formed_quality", "volume_ratio", "height_pct",
                         "volume_confirmed"]

# 分数分桶数 (用于拟合波动率映射)
N_VOL_BUCKETS = 5

# 波动率回看/预测窗口 (交易日)
VOL_WINDOW = 10


def add_shape_scores(events: pl.DataFrame) -> pl.DataFrame:
    """给形态事件加**横截面分位分数**。

    为什么用分位而不是原始值: 形态特征 (颈线高度 %、量比) 的绝对水平随
    市场状态漂移 (牛市里所有形态都"高")。转成**当日横截面分位**后,
    分数变成"今天这个形态在今天所有形态里排第几", 跨期可比。

    产出列:
      p_formed_quality / p_volume_ratio / p_height_pct / p_volume_confirmed
      shape_score: 0~100 的综合分 (四个分位的均值 × 100)
      score_bucket: 1~5 分位桶 (用于拟合波动率映射)
    """
    df = events
    if "volume_confirmed" not in df.columns:
        df = df.with_columns(pl.col("volume_confirmed").cast(pl.Float64))
    df = df.with_columns(
        pl.col("volume_confirmed").cast(pl.Float64).fill_null(0.0))

    for c in SHAPE_SCORE_FEATURES:
        df = df.with_columns(
            (pl.col(c).rank("ordinal").over("breakout_date")
             / pl.len().over("breakout_date")).alias(f"p_{c}"))
    pcols = [f"p_{c}" for c in SHAPE_SCORE_FEATURES]
    df = df.with_columns(
        pl.concat_list(pcols).list.mean().mul(100).alias("shape_score"))
    df = df.with_columns(
        pl.col("shape_score").rank("ordinal").over("breakout_date")
        .truediv(pl.len().over("breakout_date"))
        .mul(N_VOL_BUCKETS).ceil().clip(1, N_VOL_BUCKETS)
        .cast(pl.Int32).alias("score_bucket"))
    return df


def add_forward_vol(sectors: pl.DataFrame) -> pl.DataFrame:
    """给板块日线加**未来 N 日波动率** (用于拟合分数→波动率映射)。

    ⚠️ 这是**标签**, 只能用于训练窗拟合, 不能直接进交易决策。
    """
    df = sectors.sort(["symbol", "date"]).with_columns(
        pl.col("close").pct_change().over("symbol").alias("ret"))
    return df.with_columns(
        pl.col("ret").rolling_std(window_size=VOL_WINDOW)
        .shift(-VOL_WINDOW).over("symbol").alias("fwd_vol"))


def fit_vol_lookup(train: pl.DataFrame) -> dict[int, float]:
    """用**训练窗**拟合 "分数分位 → 未来波动率" 映射表。

    参数 train 必须只包含**应用时点之前**的数据, 否则就是未来函数。
    返回 {bucket: 平均未来波动率}; 样本不足的桶用全局均值兜底。
    """
    d = train.filter(pl.col("fwd_vol").is_not_null()
                     & pl.col("score_bucket").is_not_null())
    if d.height < 200:
        return {}
    overall = float(d["fwd_vol"].mean())
    lut = {b: overall for b in range(1, N_VOL_BUCKETS + 1)}
    for b, sub in d.group_by("score_bucket"):
        if sub.height >= 30:
            lut[int(b[0] if isinstance(b, (list, tuple)) else b)] = \
                float(sub["fwd_vol"].mean())
    return lut


def predict_vol(score_bucket: int, lut: dict[int, float]) -> float:
    """按分数桶取预测波动率; 映射表为空时返回一个中性值。"""
    if not lut:
        return 0.02
    return lut.get(int(score_bucket), 0.02)


def risk_weight(score_bucket: int, lut: dict[int, float],
                 floor: float = 0.5, ceil: float = 2.0) -> float:
    """等风险权重: 与预测波动率成反比, 再截断到 [floor, ceil] 倍基准权重。

    截断是必要的: 极端分数不该让仓位归零或爆炸。
    """
    if not lut:
        return 1.0
    vols = [v for v in lut.values() if v > 0]
    if not vols:
        return 1.0
    med = sorted(vols)[len(vols) // 2]
    if med <= 0:
        return 1.0
    v = predict_vol(score_bucket, lut)
    if v <= 0:
        return 1.0
    w = med / v
    return max(floor, min(ceil, w))


def describe() -> str:
    return ("形态分数: formed_quality / volume_ratio / height_pct / "
            "volume_confirmed 四者的当日横截面分位均值 (0~100)。"
            "分数稳定预测**未来波动率** (top 方向 height_pct 逐年 IC 5/5 为正), "
            "但不预测方向 —— 因此用于等风险仓位, 不用于择时。")

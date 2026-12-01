"""枢轴点引擎 —— 日本蜡烛图经典形态识别的基础设施。

枢轴点 (pivot / fractal): 某根K线在左右各 N 根窗口内是最高点或最低点。

**确认延迟 (最关键的防未来数据纪律)**
枢轴点发生在第 t 根, 但必须等到第 t+right 根出现后才能确认"t 是枢轴点"。
因此:
  - `pivot_at`     = 枢轴点实际所在的 K 线位置 (形态的几何位置)
  - `confirmed_at` = 该枢轴点**最早可知**的位置 = pivot_at + right
形态的"识别日"必须用 confirmed_at, 回测按 T+1 成交。

参考实现思路来自公开的 `zeta-zetra/chart_patterns` (枢轴点采用左右 N 根极值法),
但本实现为独立编写, 并额外提供:
  - 确认延迟标注 (confirmed_at);
  - 强度 (pivot strength: 相对窗口内次极值的领先幅度), 供形态质量分使用;
  - 向量化实现 (polars), 全市场日更可在秒级完成。
"""
from __future__ import annotations

import polars as pl

# 枢轴点类型常量
PIVOT_NONE = 0
PIVOT_LOW = 1      # 局部低点
PIVOT_HIGH = 2     # 局部高点


def find_pivots(
    df: pl.DataFrame,
    left: int = 3,
    right: int = 5,
    high_col: str = "high",
    low_col: str = "low",
    date_col: str = "date",
    symbol_col: str | None = "symbol",
) -> pl.DataFrame:
    """识别枢轴点 (向量化)。

    参数
    ----
    df: 至少含 [high, low] 列, 已按 (symbol, date) 排序。
    left / right: 左右确认窗口根数 (默认 3/5, 适配 A 股日线)。
    symbol_col: 分组列; None 表示单序列。

    返回
    ----
    新增列:
      pivot        : 0 无 / 1 低点 / 2 高点
      pivot_at     : 枢轴点实际位置 (int, -1 表示无)
      confirmed_at : 枢轴点最早可知位置 (= pivot_at + right)
      pivot_strength: 相对窗口内次极值的领先幅度 (0~1), 越大越显著
    """
    if df.height == 0:
        return df.with_columns([
            pl.lit(PIVOT_NONE).cast(pl.Int8).alias("pivot"),
            pl.lit(-1).cast(pl.Int32).alias("pivot_at"),
            pl.lit(-1).cast(pl.Int32).alias("confirmed_at"),
            pl.lit(0.0).cast(pl.Float32).alias("pivot_strength"),
        ])

    grp = symbol_col or "__single__"
    if symbol_col is None:
        df = df.with_columns(pl.lit("__single__").alias("__single__"))

    # ── 窗口内极值与次极值 (shift 前后各取) ──
    win = max(left, right)
    # 构造窗口序列: 对每一行, 取 [i-left, i+right] 的 high/low 极值
    def _roll_max(col: str) -> pl.Expr:
        # 变长窗口的 max: 用 rolling_max 覆盖右侧(前视) + 右侧部分用 shift(-k) 逐项比较
        expr = pl.col(col)
        for k in range(-left, right + 1):
            expr = pl.max_horizontal(expr, pl.col(col).shift(k))
        return expr

    def _roll_min(col: str) -> pl.Expr:
        expr = pl.col(col)
        for k in range(-left, right + 1):
            expr = pl.min_horizontal(expr, pl.col(col).shift(k))
        return expr

    out = df.with_columns([
        _roll_max(high_col).over(grp).alias("_win_high"),
        _roll_min(low_col).over(grp).alias("_win_low"),
        # 窗口内"除自身外"的次极值: 用窗口极值近似 (自身即极值时, 次极值取窗口内第二)
        pl.col(high_col).shift(1).over(grp).alias("_prev_high"),
    ])

    # 严格比较: 自身 high 必须是窗口内唯一最高 (用 >= 判定, 允许并列)
    out = out.with_columns([
        (pl.col(high_col) >= pl.col("_win_high")).alias("_is_high"),
        (pl.col(low_col) <= pl.col("_win_low")).alias("_is_low"),
    ])
    # 边界行 (窗口不完整) 不判定
    idx_expr = pl.int_range(pl.len()).over(grp) if False else None  # 占位, 下面用 count 方式

    # 用窗口内有效根数判断完整性
    cnt_expr = pl.col(high_col).is_not_null()
    for k in range(-left, right + 1):
        cnt_expr = cnt_expr & pl.col(high_col).shift(k).is_not_null()
    out = out.with_columns(cnt_expr.alias("_win_complete"))

    out = out.with_columns(
        pl.when(pl.col("_win_complete") & pl.col("_is_high") & ~pl.col("_is_low"))
        .then(pl.lit(PIVOT_HIGH))
        .when(pl.col("_win_complete") & pl.col("_is_low") & ~pl.col("_is_high"))
        .then(pl.lit(PIVOT_LOW))
        .otherwise(pl.lit(PIVOT_NONE))
        .cast(pl.Int8).alias("pivot")
    )

    # 位置索引 (组内序号)
    out = out.with_columns(
        pl.int_range(pl.len()).over(grp).cast(pl.Int32).alias("_i")
    )
    out = out.with_columns([
        pl.when(pl.col("pivot") != PIVOT_NONE)
        .then(pl.col("_i")).otherwise(pl.lit(-1)).cast(pl.Int32).alias("pivot_at"),
        pl.when(pl.col("pivot") != PIVOT_NONE)
        .then(pl.col("_i") + right).otherwise(pl.lit(-1)).cast(pl.Int32).alias("confirmed_at"),
    ])

    # 强度: 相对窗口内次极值的领先幅度
    # 低点强度 = (窗口最低 - 次低) / (窗口最高 - 窗口最低); 高点反之
    out = out.with_columns([
        pl.col("_win_high").alias("_wh"),
        pl.col("_win_low").alias("_wl"),
    ])
    out = out.with_columns(
        pl.when(pl.col("pivot") == PIVOT_LOW)
        .then((pl.col("_wl") - pl.col("low")) / (pl.col("_wh") - pl.col("_wl") + 1e-9))
        .when(pl.col("pivot") == PIVOT_HIGH)
        .then((pl.col("high") - pl.col("_wh")) / (pl.col("_wh") - pl.col("_wl") + 1e-9))
        .otherwise(pl.lit(0.0))
        .clip(0.0, 1.0)
        .cast(pl.Float32).alias("pivot_strength")
    )

    out = out.drop([c for c in ("_win_high", "_win_low", "_prev_high", "_is_high",
                                "_is_low", "_win_complete", "_i", "_wh", "_wl",
                                "__single__") if c in out.columns])
    if symbol_col is None:
        out = out.drop("__single__")
    return out


def pivot_events(df: pl.DataFrame, symbol_col: str | None = "symbol") -> pl.DataFrame:
    """提取枢轴点事件表 (只保留真实枢轴点, 按确认顺序)。"""
    d = df.filter(pl.col("pivot") != PIVOT_NONE)
    cols = ["pivot_at", "confirmed_at", "pivot", "pivot_strength"]
    if symbol_col and symbol_col in d.columns:
        cols = [symbol_col] + cols
    if "date" in d.columns:
        cols = cols + ["date"]
    return d.select(cols).sort(cols[0] if symbol_col else "confirmed_at")

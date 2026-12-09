#!/usr/bin/env python3
"""大盘周期状态机 —— 三指数共振确认 (上证 / 深证成指 / 创业板指)。

设计原则 (对应需求文档 §2.1):
  1. 三个指数**各自独立**判定形态与周期状态;
  2. **突破 (S4) 需全票确认**: 三者都完成底部构筑且都放量突破 → 才算大盘突破;
     缺一个 → 判为 "背离/不确认", 最高按 S3 轻仓试错;
  3. **看谁强定风格**: 确认后比较三者相对强度, 最强者决定主攻板块风格;
  4. 其余状态按**短板原则**聚合: 任一指数见顶/破位 → 总仓位先降。

输出: 每个交易日一行
  date | state | pos_cap(仓位上限) | style(风格) | sh/sz/cyb 各自状态 | 确认说明

用法:
  .venv/bin/python 脚本/工具/market_regime.py                    # 全历史打标
  .venv/bin/python 脚本/工具/market_regime.py --show 2026-11-01  # 看最近区间
"""
from __future__ import annotations
import sys

import argparse
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
IDX_DIR = ROOT / "data" / "akshare_cn_1d"

INDEXES = {
    "SH000001": ("上证指数", "sh"),
    "SZ399001": ("深证成指", "sz"),
    "SZ399006": ("创业板指", "cyb"),
}

# 状态定义
S_DOWN = "S1_下跌中"
S_BOTTOM = "S2_缩量见底"
S_PREPARE = "S3_准备反弹"
S_BREAK = "S4_形态突破"
S_TREND = "S5_趋势中"
S_TOP_EARLY = "S6a_顶部预警"
S_TOP = "S6_见顶趋势结束"

STATE_RANK = {S_DOWN: 1, S_BOTTOM: 2, S_PREPARE: 3, S_BREAK: 4, S_TREND: 5, S_TOP: 1}

# 仓位上限 (按需求文档 §2.2; 顶部预警介于趋势与确认见顶之间)
POS_CAP = {
    S_DOWN: 0.20, S_BOTTOM: 0.30, S_PREPARE: 0.50,
    S_BREAK: 0.80, S_TREND: 0.90, S_TOP_EARLY: 0.50, S_TOP: 0.20,
}


def load_index(code: str) -> pl.DataFrame:
    df = pl.read_csv(IDX_DIR / f"{code}.csv", columns=["date", "open", "high", "low", "close", "volume"])
    df = df.with_columns(pl.col("date").str.to_date())
    return df.sort("date")


def add_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算指数级特征: 均线、量能分位、ATR、突破位、平台收敛。"""
    df = df.with_columns([
        pl.col("close").rolling_mean(20).alias("ma20"),
        pl.col("close").rolling_mean(60).alias("ma60"),
        pl.col("close").rolling_mean(120).alias("ma120"),
        pl.col("close").rolling_max(60).alias("hh60"),
        pl.col("close").rolling_min(60).alias("ll60"),
        pl.col("close").rolling_max(120).alias("hh120"),
        pl.col("close").rolling_min(120).alias("ll120"),
        (pl.col("high") - pl.col("low")).alias("hl"),
    ])
    df = df.with_columns([
        (pl.col("hl") / pl.col("close").shift(1)).rolling_mean(14).alias("atr14"),
        pl.col("volume").rolling_mean(20).alias("vma20"),
        pl.col("volume").rolling_mean(60).alias("vma60"),
    ])
    # 量能分位 (当前量 / 近60日均量)
    df = df.with_columns((pl.col("volume") / pl.col("vma60")).alias("vol_ratio"))
    # 布林带宽 (收敛度): (上轨-下轨)/中轨
    mid = pl.col("close").rolling_mean(20)
    sd = pl.col("close").rolling_std(20)
    df = df.with_columns((4 * sd / mid).alias("bb_width"))
    df = df.with_columns([
        (pl.col("close") / pl.col("ma20") - 1).alias("px_ma20"),
        (pl.col("close") / pl.col("ma60") - 1).alias("px_ma60"),
        (pl.col("close") / pl.col("hh120") - 1).alias("from_120hh"),
        (pl.col("close") / pl.col("ll120") - 1).alias("from_120ll"),
    ])
    # 布林带宽的历史分位 (收敛度阈值): 近60日带宽的 40% 分位
    df = df.with_columns(
        pl.col("bb_width").rolling_quantile(0.4, window_size=60).alias("bb_width_q40")
    )
    # 突破: 收盘创 60 日新高 + 放量
    df = df.with_columns([
        (pl.col("close") >= pl.col("hh60").shift(1)).alias("breakout60"),
        (pl.col("vol_ratio") >= 1.5).alias("vol_surge"),
    ])
    # 地量: 近60日量能最低分位附近
    df = df.with_columns(
        (pl.col("vol_ratio") <= pl.col("vol_ratio").rolling_min(60).quantile(0.2))
        .alias("dry_up")
    )
    # ── 顶部预警特征 (见顶要早, 不能等跌破MA20) ──
    df = df.with_columns([
        # 长上影: 上影线占全幅比例 (收盘远低于最高)
        ((pl.col("high") - pl.col("close")) / (pl.col("high") - pl.col("low")).clip(lower_bound=1e-9))
        .alias("upper_shadow"),
        # 连续上涨天数 (近10日内收涨的天数)
        pl.col("close").pct_change().rolling_sum(10, min_samples=1).alias("up_days10"),
        # 5日涨幅 (动量)
        (pl.col("close") / pl.col("close").shift(5) - 1).alias("mom5"),
        # 20日涨幅
        (pl.col("close") / pl.col("close").shift(20) - 1).alias("mom20"),
    ])
    # 价量背离: 价格创新高但量能未创新高 (近20日)
    df = df.with_columns([
        pl.col("volume").rolling_max(20).alias("vmax20"),
        (pl.col("close") >= pl.col("close").rolling_max(20).shift(1)).alias("new_high20"),
    ])
    df = df.with_columns(
        (pl.col("new_high20") & (pl.col("volume") < 0.85 * pl.col("vmax20")))
        .alias("price_vol_divergence")
    )
    # 动能衰减: 5日动量 < 前5日动量 (涨速变慢)
    df = df.with_columns(
        (pl.col("mom5") < pl.col("mom5").shift(5)).alias("momentum_decay")
    )
    return df


def classify_one(df: pl.DataFrame) -> pl.DataFrame:
    """单个指数的状态判定 (逐行, 只用当日及以前信息)。"""
    rows = df.to_dicts()
    out = []
    for i, r in enumerate(rows):
        if r["ma120"] is None or r["hh60"] is None:
            out.append(None)
            continue
        ma20, ma60, ma120 = r["ma20"], r["ma60"], r["ma120"]
        c = r["close"]
        # 趋势判定
        trend_up = c > ma20 > ma60 > ma120
        trend_dn = c < ma20 < ma60 < ma120
        px60 = r["px_ma60"]
        px120 = r["px_ma60"]
        # ── 见顶判定 (两级: 早期预警 / 确认) ──
        high_zone = r["from_120hh"] > -0.08          # 处于120日高位区
        # 早期预警: 高位 + 至少两个顶部迹象 (长上影/量价背离/动能衰减/滞涨)
        top_early_signals = sum([
            bool(r["upper_shadow"] and r["upper_shadow"] > 0.5),      # 长上影
            bool(r["price_vol_divergence"]),                          # 价量背离
            bool(r["momentum_decay"] and r["mom5"] > 0.02),           # 涨速衰减但仍在涨
            bool(r["vol_ratio"] > 1.4 and r["mom5"] < 0.005),        # 放量滞涨
        ])
        top_early = high_zone and top_early_signals >= 2
        # 确认见顶: 高位 + 放量滞涨 + 跌破MA20 (原判定)
        top_confirm = (high_zone and r["vol_ratio"] > 1.3
                       and r["px_ma20"] < 0 and c < ma20)
        # 见底特征: 深度回撤 + 地量 + 不再创新低
        bottom_signal = (r["from_120ll"] < 0.12 and r["vol_ratio"] < 0.8
                         and c > r["ll60"])
        # 突破: 创60日新高且放量, 且站上 ma60
        breakout = bool(r["breakout60"]) and bool(r["vol_surge"]) and c > ma60
        # 突破准备: 接近前高 + 收敛 + 温和放量
        near_break = (r["from_120hh"] > -0.04 and r["bb_width"] is not None
                      and r["bb_width_q40"] is not None
                      and r["bb_width"] < r["bb_width_q40"]
                      and r["vol_ratio"] > 1.0)

        if top_confirm:
            st = S_TOP
        elif top_early:
            st = S_TOP_EARLY
        elif breakout:
            st = S_BREAK
        elif trend_up:
            st = S_TREND
        elif bottom_signal:
            st = S_BOTTOM
        elif near_break and c > ma60:
            st = S_PREPARE
        elif trend_dn or px60 < -0.08:
            st = S_DOWN
        else:
            st = S_PREPARE
        out.append(st)
    return df.with_columns(pl.Series("state", out, dtype=pl.Utf8))


def build() -> pl.DataFrame:
    per_index = {}
    for code, (label, key) in INDEXES.items():
        df = add_features(load_index(code))
        df = classify_one(df)
        per_index[key] = df.select(["date", "state", "close", "px_ma20", "px_ma60",
                                    "vol_ratio", "bb_width", "from_120hh"])
        print(f"{label}: {df.height} 行, {df['date'].min()} ~ {df['date'].max()}", flush=True)

    # 合并三指数
    base = per_index["sh"].select(["date"]).join(
        per_index["sh"].select(["date", pl.col("state").alias("sh_state"),
                                pl.col("close").alias("sh_close"),
                                pl.col("px_ma20").alias("sh_px20")]),
        on="date", how="left")
    for key, tag in (("sz", "sz"), ("cyb", "cyb")):
        base = base.join(
            per_index[key].select(["date", pl.col("state").alias(f"{tag}_state"),
                                   pl.col("close").alias(f"{tag}_close"),
                                   pl.col("px_ma20").alias(f"{tag}_px20")]),
            on="date", how="left")
    base = base.with_columns([
        pl.col("sh_state").fill_null(S_PREPARE),
        pl.col("sz_state").fill_null(S_PREPARE),
        pl.col("cyb_state").fill_null(S_PREPARE),
    ])
    return base


def aggregate(base: pl.DataFrame) -> pl.DataFrame:
    """三指数聚合: 突破全票确认 + 短板原则 + 风格判定。"""
    rows = base.to_dicts()
    out = []
    for r in rows:
        sts = {"sh": r["sh_state"], "sz": r["sz_state"], "cyb": r["cyb_state"]}
        n_break = sum(1 for v in sts.values() if v == S_BREAK)
        n_top = sum(1 for v in sts.values() if v == S_TOP)
        n_top_e = sum(1 for v in sts.values() if v == S_TOP_EARLY)
        n_down = sum(1 for v in sts.values() if v == S_DOWN)
        # 风格: 三者相对强度 (距ma20) 取最高
        strengths = {}
        for k, tag in (("sh", "sh"), ("sz", "sz"), ("cyb", "cyb")):
            px20 = r.get(f"{tag}_px20")
            strengths[k] = px20 if px20 is not None else -9.0
        style = max(strengths, key=strengths.get)

        # 风险等级轴 (短板原则): 下跌1 见底2 准备3 突破4 趋势5; 见顶为独立降级信号
        RISK = {S_DOWN: 1, S_BOTTOM: 2, S_PREPARE: 3, S_BREAK: 4, S_TREND: 5,
                S_TOP_EARLY: 4, S_TOP: 1}

        if n_break == 3:
            state, note = S_BREAK, "三指数全票突破"
        elif n_break >= 1:
            # 部分突破 = 背离: 按短板取其余两者的最弱, 但至少不低于准备态
            others = [RISK[v] for v in sts.values() if v != S_BREAK]
            weakest = min(others) if others else 3
            state = S_PREPARE if weakest >= 3 else (
                S_BOTTOM if weakest == 2 else S_DOWN)
            note = f"突破不确认({n_break}/3)，指数背离，降级为{state}"
        elif n_top >= 1:
            state, note = S_TOP, "任一指数见顶，短板原则降仓"
        elif n_top_e >= 2:
            state, note = S_TOP_EARLY, f"{n_top_e}/3 指数出现顶部迹象，预警减仓"
        elif n_down >= 1 and min(RISK[v] for v in sts.values()) == 1:
            # 任一指数在下跌 → 短板原则取下跌 (三指数全涨才允许进攻)
            state = S_DOWN if n_down >= 2 else S_BOTTOM
            note = "多数指数下跌" if n_down >= 2 else "有指数仍在下跌，短板降级"
        else:
            weakest = min(RISK[v] for v in sts.values())
            state = {1: S_DOWN, 2: S_BOTTOM, 3: S_PREPARE,
                     4: S_BREAK, 5: S_TREND}[weakest]
            if all(v == S_BOTTOM for v in sts.values()):
                note = "三指数同步缩量见底"
            elif all(v == S_TREND for v in sts.values()):
                note = "三指数同步趋势中"
            else:
                note = f"短板取最弱指数({state})"
        out.append({
            "date": r["date"], "state": state, "pos_cap": POS_CAP[state],
            "style": style, "note": note,
            "sh_state": r["sh_state"], "sz_state": r["sz_state"], "cyb_state": r["cyb_state"],
        })
    return _smooth(pl.DataFrame(out))


def _smooth(reg: pl.DataFrame, confirm_days: int = 2) -> pl.DataFrame:
    """状态平滑: 连续 N 日同标签才确认切换 (需求文档 §2.3)。

    规则:
      - **降级方向 (风险变高)**: 立即生效 —— 见顶/下跌信号不能等确认, 否则顶没了。
      - **升级方向 (风险变低)**: 需连续 N 日同标签才切换 —— 避免一日噪音反复打脸。
      - 同一"方向"的标签互相不打断计数 (如 S6a→S6 都算降级链)。
    """
    rows = reg.to_dicts()
    states = [r["state"] for r in rows]
    out_state = []
    cur = states[0] if states else S_PREPARE
    pending = None
    pending_cnt = 0

    def risk(state: str) -> int:
        # 数值越大=风险越高 (降级 = 风险上升)
        # 注意: 顶部预警(S6a) 与 趋势(S5) 必须分属不同风险级, 否则
        # "趋势↔预警"会互相打断, 出现每 1-2 天一次的抖动。
        return {S_TREND: 1, S_BREAK: 2, S_PREPARE: 3, S_TOP_EARLY: 4,
                S_BOTTOM: 5, S_DOWN: 6, S_TOP: 7}[state]

    # 需要确认才能切换的"同级别"标签对 (互相打断会造成抖动)
    SAME_LEVEL_PAIRS = {
        frozenset({S_PREPARE, S_BREAK}),     # 突破被打回准备态
        frozenset({S_PREPARE, S_TREND}),     # 准备→趋势
        frozenset({S_BREAK, S_TREND}),       # 突破→趋势
        frozenset({S_BOTTOM, S_DOWN}),       # 见底↔下跌
        frozenset({S_TOP_EARLY, S_PREPARE}),  # 预警↔准备
        frozenset({S_TOP_EARLY, S_TREND}),    # 预警↔趋势
    }

    for st in states:
        if st == cur:
            pending, pending_cnt = None, 0
            out_state.append(cur)
            continue
        same_level = frozenset({cur, st}) in SAME_LEVEL_PAIRS
        if risk(st) > risk(cur) and not same_level:
            # 降级: 立即切换
            cur = st
            pending, pending_cnt = None, 0
            out_state.append(cur)
            continue
        # 升级 / 同级别互换: 需连续确认
        if st == pending:
            pending_cnt += 1
        else:
            pending, pending_cnt = st, 1
        need = confirm_days
        if cur == S_TOP_EARLY and st == S_TREND:
            need = confirm_days + 1   # 预警解除更谨慎
        if pending_cnt >= need:
            cur = pending
            pending, pending_cnt = None, 0
        out_state.append(cur)

    return reg.with_columns(
        pl.Series("state_raw", states, dtype=pl.Utf8),
        pl.Series("state", out_state, dtype=pl.Utf8),
    ).with_columns(
        pl.col("state").replace_strict({k: v for k, v in POS_CAP.items()},
                                       default=pl.col("pos_cap")).alias("pos_cap")
    ).with_columns(
        pl.when(pl.col("state") != pl.col("state_raw"))
          .then(pl.lit("平滑确认后切换"))
          .otherwise(pl.col("note")).alias("note")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", default=None, help="只显示该日期之后的区间")
    ap.add_argument("--out", default=str(ROOT / "reports" / "market_regime" / "regime_daily.csv"))
    args = ap.parse_args()

    print("计算三指数特征与状态 ...", flush=True)
    base = build()
    print("聚合大盘状态 ...", flush=True)
    reg = aggregate(base)

    if args.show:
        sel = reg.filter(pl.col("date") >= pl.lit(args.show))
        pl.Config.set_tbl_rows(80)
        print(sel.select(["date", "state", "pos_cap", "style", "note",
                           "sh_state", "sz_state", "cyb_state"]))
        print("\n状态分布:")
        print(sel.group_by("state").len().sort("len", descending=True))
    else:
        pl.Config.set_tbl_rows(60)
        print(reg.tail(30).select(["date", "state", "pos_cap", "style", "note"]))
        print("\n全历史状态分布:")
        print(reg.group_by("state").len().sort("len", descending=True))
        print("\n按年统计(当前态占比):")
        reg2 = reg.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 4).alias("y"))
        print(reg2.group_by("y", "state").len().sort(["y", "len"], descending=[False, True]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reg.write_csv(out)
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()

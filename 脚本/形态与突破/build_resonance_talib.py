"""板块级 TA-Lib 形态接入三层共振 —— 构建增强事件表。

## 背景

TA-Lib 形态在**个股级**已验证无效 (与随机选股无差异, 见
`docs/strategies/sector_pattern_breakout/TALIB_BACKTEST_2023.md`),
但在**板块级**事件研究里有统计显著性 (20 个 CDL* 形态过 Bonferroni)。

所以正确的用法是: **形态只出现在板块层**, 作为板块的辅助筛选维度。

## 本脚本做什么

把"板块的 TA-Lib 形态信号"挂到已有的共振事件表上:

    对每个 (板块, 几何突破日) 事件, 找出 ±W 天内该板块触发的所有
    TA-Lib 形态, 记成:
      - talib_patterns   : 形态列表
      - talib_n          : 形态个数
      - talib_directions: 方向集合
      - talib_has_*     : 是否命中特定形态 (按统计显著性分组)

## 为什么用"共现"而不是"替换"

现有共振事件的板块层是**几何形态的颈线突破** (double_bottom / cup_handle …)。
TA-Lib 的 CDL* 是**1~3 根 K 线的形态**, 两者在时间尺度上不同, 不是替代关系。

所以这里检验的是: **在几何突破之外, 板块再出现 TA-Lib 形态, 是否有增量?**

这正是"三层共振"里板块层的正确形态用法。

## 输出

`reports/pattern_events/resonance_talib.parquet`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

EVENTS = ROOT / "reports/pattern_events/resonance_events.parquet"
TALIB = ROOT / "reports/pattern_events/talib_sector_patterns.parquet"

# 板块级事件研究里过 Bonferroni (|t| >= 2.97 for 183 组合) 的 TA-Lib 形态。
#
# ⚠️ 这份名单是**全样本**挖出来的 —— 用它做过滤会让回测结果乐观。
#    所以本脚本只把它作为**分组标签**产出 (供描述性分析),
#    真正用来做决策的形态选择必须走 walk-forward (见 talib_walkforward.py)。
SIGNIFICANT_TALIB: tuple[str, ...] = (
    "shooting_star",       # 射击之星   t=+14.24
    "three_line_strike",   # 三线打击   t=+9.77
    "gravestone_doji",     # 墓碑十字   t=+8.70
    "morning_star",        # 晨星       t=+8.41
    "short_candle",        # 短蜡烛     t=+7.42
    "closing_marubozu",    # 收盘缺影线 t=+6.69
    "hanging_man",         # 上吊线     t=+4.73
    "inverted_hammer",     # 倒锤头     t=+4.65
    "up_down_gap",         # 向上/下跳空三法 t=+4.26
    "advance_block",       # 大敌当前   t=+4.07
    "spinning_top",        # 纺锤       t=+4.07
    "marubozu",            # 光头光脚   t=+3.89
    "doji",                # 十字       t=+3.77
    "long_legged_doji",    # 长脚十字   t=+3.77
    "three_stars",         # 三星       t=+3.63
    "thrusting_pattern",   # 插入       t=+3.23
    "three_white_soldiers",  # 三个白兵 t=+3.19
    "rickshaw_man",        # 黄包车夫   t=+3.15
    "high_wave_candle",    # 风高浪大线 t=+3.03
    "hammer",              # 锤头       t=-18.22 (最差, 用于对照)
)


def attach_talib(ev: pl.DataFrame, tal: pl.DataFrame, W: int) -> pl.DataFrame:
    """给共振事件挂上 ±W 内的板块 TA-Lib 形态。"""
    # 按板块把形态信号分组索引
    by_sector: dict[str, list[tuple[object, str, str]]] = {}
    for r in tal.select(["symbol", "signal_date", "pattern", "direction"]).iter_rows(named=True):
        by_sector.setdefault(r["symbol"], []).append(
            (r["signal_date"], r["pattern"], r["direction"]))

    sig_set = set(SIGNIFICANT_TALIB)
    rows = []
    for r in ev.iter_rows(named=True):
        s, sd = r["sector"], r["sector_date"]
        pats: list[str] = []
        dirs: set[str] = set()
        sig_pats: list[str] = []
        for d, p, dr in by_sector.get(s, ()):
            if abs((d - sd).days) <= W:
                pats.append(p)
                dirs.add(dr)
                if p in sig_set:
                    sig_pats.append(p)
        rows.append({
            "talib_n": len(pats),
            "talib_patterns": ",".join(sorted(set(pats))),
            "talib_directions": ",".join(sorted(dirs)),
            "talib_sig_n": len(sig_pats),
            "talib_sig_patterns": ",".join(sorted(set(sig_pats))),
            "talib_has_sig": len(sig_pats) > 0,
            "talib_has_bullish": "bullish" in dirs,
            "talib_has_bearish": "bearish" in dirs,
            "talib_has_neutral": "neutral" in dirs,
            "talib_has_hammer": "hammer" in pats,
        })
    return ev.with_columns(pl.DataFrame(rows))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="0,3,5,10,20")
    ap.add_argument("--out", default=str(
        ROOT / "reports/pattern_events/resonance_talib.parquet"))
    args = ap.parse_args()
    windows = [int(x) for x in args.windows.split(",") if x.strip()]

    ev = pl.read_parquet(EVENTS)
    tal = pl.read_parquet(TALIB).select(
        ["symbol", "signal_date", "pattern", "direction"])
    print(f"共振事件 {ev.height} 行 | 板块形态信号 {tal.height} 条 "
          f"({tal['symbol'].n_unique()} 个板块)")

    frames = []
    for W in windows:
        d = ev.filter(pl.col("W") == W)
        if d.is_empty():
            continue
        print(f"\nW={W}: 处理 {d.height} 个事件 ...")
        out = attach_talib(d, tal, W)
        n_any = int((out["talib_n"] > 0).sum())
        n_sig = int(out["talib_has_sig"].sum())
        print(f"  ±{W} 天内有形态: {n_any} ({n_any / max(out.height,1):.1%})")
        print(f"  ±{W} 天内有显著形态: {n_sig} ({n_sig / max(out.height,1):.1%})")
        frames.append(out)

    result = pl.concat(frames, how="diagonal_relaxed")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.out)
    print(f"\n已写出 {args.out} ({result.height} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

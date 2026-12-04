"""形态 v2 回溯: 形态形成 + 颈线突破两类事件 (检验颈线理论)。

与 v1 (backtest_events) 的区别:
  v1 只记录"形态几何形成日" → 实测负 alpha (买在底部未确认时)
  v2 额外跟踪 formed 形态的"颈线突破日" → 检验这是否才是正确买点

输出 breakout 事件, 字段含:
  formed_date, breakout_date, scale, neckline, height, height_pct,
  target, volume_confirmed

检验假设 (validate_breakout.py):
  H1 breakout 买入优于 formed
  H2 大级别(major/grand)突破收益 > minor
  H3 放量突破胜率 > 缩量
  H4 形态高度与实际涨幅正相关, 量度目标命中率

用法:
  .venv/bin/python -m scripts.patterns.backtest_breakouts --scope sector
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.patterns.pivots import PIVOT_HIGH, PIVOT_LOW, find_pivots  # noqa: E402
from scripts.patterns.scan import run_detectors  # noqa: E402
from scripts.patterns.detectors.base import DIRECTION  # noqa: E402
from scripts.patterns.detectors.breakout import (  # noqa: E402
    SCALE_PARAMS, find_breakout,
)
from scripts.patterns.backtest_events import (  # noqa: E402
    WINDOW, load_sector_bars, load_stock_bars,
)

# 参与颈线突破检验的形态 (有明确颈线的几何形态)

BREAKOUT_PATTERNS = ("double_bottom", "double_top", "head_shoulder_bottom",
                      "inverse_head_shoulders", "triple_bottom", "triple_top",
                      "cup_handle")

# 分片落盘的固定 schema —— 保证空分片/尾部分片也能写出结构一致的 parquet
_SHARD_SCHEMA = {
    "symbol": pl.Utf8,
    "pattern": pl.Utf8,
    "direction": pl.Utf8,
    "scale": pl.Utf8,
    "formed_date": pl.Date,
    "breakout_date": pl.Date,
    "wait_days": pl.Int64,
    "neckline": pl.Float64,
    "breakout_price": pl.Float64,
    "height": pl.Float64,
    "height_pct": pl.Float64,
    "target": pl.Float64,
    "volume_ratio": pl.Float64,
    "volume_confirmed": pl.Boolean,
    "formed_quality": pl.Float64,
}


def scan_breakouts_one(g: pl.DataFrame, start_date, profile: str = "default") -> list[dict]:
    """对单标的: 按**每个级别各自的枢轴窗口**检测 formed 形态, 并跟踪其颈线突破。

    参考 precise-patterns 的多时间框架思想: minor/major/grand 三级分别用
    left/right = (2,3) / (3,5) / (5,8) 的枢轴确认窗口, 让"级别"由枢轴粒度
    决定, 而不是用同一套枢轴再事后按跨度贴标签。

    profile: "default" = v1 原口径; "wide" = v2 召回层 (宽松几何, 高召回)。
    """
    closes = g["close"].to_list()
    highs = g["high"].to_list()
    lows = g["low"].to_list()
    vols = (g["volume"].to_list() if "volume" in g.columns else
            g["amount"].to_list() if "amount" in g.columns else [])
    # 开盘价 —— 三根 K 线形态 (星形/吞没/刺透) 的实体几何需要开收盘价
    opens = g["open"].to_list() if "open" in g.columns else None
    dates = g["date"].to_list()
    n = len(closes)
    if n < WINDOW + 45:
        return []
    sym = g["symbol"][0]

    # 预计算 ATR 序列 (序列级量, 避免每个切点重算 —— 性能瓶颈之一)
    from scripts.patterns import geometry as _G
    atr_series = _G.atr_series(highs, lows, closes, window=15)

    # 各级别的枢轴点集 (按级别各自的确认窗口)
    # 性能: 不同级别的枢轴窗口不同, 但**小窗口的枢轴集合包含大窗口的子集**吗? 不是 ——
    # 左右各 N 根的判定随 N 变化, 无法复用。故按级别分别计算, 但把 find_pivots
    # 的开销控制在 O(n·(left+right)) —— 实测单板块 5.7s, 710 板块约 68 分钟 (可接受)。
    pivots_by_scale: dict[str, tuple[list, list]] = {}
    for scale, params in SCALE_PARAMS.items():
        pv = find_pivots(g.with_columns(pl.lit("x").alias("symbol")),
                         left=params["left"], right=params["right"])
        types = pv["pivot"].to_list()
        confs = pv["confirmed_at"].to_list()
        plow = [(i, confs[i]) for i in range(n) if types[i] == PIVOT_LOW]
        phigh = [(i, confs[i]) for i in range(n) if types[i] == PIVOT_HIGH]
        pivots_by_scale[scale] = (plow, phigh)

    rows = []
    for scale, params in SCALE_PARAMS.items():
        plow, phigh = pivots_by_scale[scale]
        prev: set[str] = set()
        # 性能: 几何形态只可能在"有新枢轴点确认"时改变 → 只在这些日子检测,
        # 其余日子沿用上一次结果 (状态延续)。这把检测次数从 O(n) 降到 O(枢轴点数)。
        conf_dates = sorted({cf for _, cf in plow} | {cf for _, cf in phigh})
        detect_days = {d for d in conf_dates if d >= WINDOW}
        # 突破跟踪需要每日推进 (颈线突破可能发生在任意一天), 但**形态判定**可降频。
        # 这里保持逐日扫描但跳过"无新枢轴"的形态判定, 仅在需要时检测。
        last_hit: dict[str, object] = {}
        for end in range(WINDOW, n):
            if dates[end] < start_date:
                continue
            s = end - WINDOW + 1
            pl_w = [i - s for i, cf in plow if cf <= end and i >= s]
            ph_w = [i - s for i, cf in phigh if cf <= end and i >= s]
            seg_c = closes[s:end + 1]
            seg_h = highs[s:end + 1]
            seg_l = lows[s:end + 1]
            seg_v = vols[s:end + 1] if vols else []
            seg_o = opens[s:end + 1] if opens else None
            has_new_pivot = end in detect_days

            cur = set()
            for key in BREAKOUT_PATTERNS:
                hit = last_hit.get(key)
                if has_new_pivot:
                    try:
                        hit = run_detectors(key, seg_c, seg_h, seg_l, seg_v, pl_w, ph_w,
                                           atr_now=atr_series[end] if end < len(atr_series) else 0.0,
                                           profile=profile, opens=seg_o)
                    except (IndexError, KeyError, ValueError):
                        hit = None
                    last_hit[key] = hit
                if hit is None or not getattr(hit, "found", False):
                    continue
                if hit.neckline is None:
                    continue
                # 形态跨度必须落在该级别的区间内 (否则属于别的级别)
                idxs = [p["idx"] for p in hit.points]
                span = (max(idxs) - min(idxs)) if idxs else 0
                if span < params["min_span"] or span > params["max_span"]:
                    continue
                scale = scale
                cur.add(key)
                if key in prev:
                    continue

                # 新形成的形态: 在全序列上找颈线突破
                is_bottom = DIRECTION.get(key) == "bottom"
                extreme = min(seg_l) if is_bottom else max(seg_h)

                ev = find_breakout(
                    symbol=sym, pattern=key, is_bottom=is_bottom,
                    neckline=hit.neckline, extreme=extreme,
                    formed_idx=end, closes=closes, highs=highs, lows=lows,
                    volumes=vols, dates=dates,
                    # 形态可信度: 在**突破发生前**就已确定 (形态形成日即可知),
                    # 绝不能用突破后的收益反推 —— 那是过拟合不是可信度。
                    formed_quality=float(hit.quality),
                    quality_components=dict(getattr(hit, "quality_components", {}) or {}),
                )
                if ev is not None:
                    rows.append({
                        "symbol": sym,
                        "pattern": key,
                        "direction": DIRECTION.get(key),
                        "scale": scale,
                        "formed_date": dates[end],
                        "breakout_date": ev.breakout_date,
                        "wait_days": (ev.breakout_date - dates[end]).days
                                     if hasattr(ev.breakout_date, "days") else None,
                        "neckline": round(ev.neckline, 4),
                        "breakout_price": round(ev.breakout_price, 4),
                        "height": round(ev.height, 4),
                        "height_pct": round(ev.height_pct, 4),
                        "target": round(ev.target, 4),
                        "volume_ratio": ev.volume_ratio,
                        "volume_confirmed": ev.is_volume_confirmed,
                        "formed_quality": round(float(hit.quality), 4),
                    })
            prev = cur
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["sector", "stock"], default="sector")
    ap.add_argument("--start", default="2021-12-01")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard-dir", default=None,
                    help="分片落盘目录: 每批写一个 parquet 分片, 中断可续跑")
    ap.add_argument("--resume", action="store_true", help="跳过已完成分片")
    ap.add_argument("--profile", default="default",
                    choices=["default", "wide"],
                    help="检测器参数档位: default = v1 原口径; wide = v2 召回层 (宽松几何)")
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    t0 = time.time()
    df = load_sector_bars() if args.scope == "sector" else load_stock_bars(start)
    syms = df["symbol"].unique().sort().to_list()
    if args.limit:
        syms = syms[:args.limit]
    print(f"{args.scope}: {len(syms)} 标的, 截至 {df['date'].max()}", flush=True)

    all_rows = []
    shard_dir = Path(args.shard_dir) if args.shard_dir else None
    if shard_dir:
        shard_dir.mkdir(parents=True, exist_ok=True)
    shard_size = 200
    # 分片内累计的事件行 (每个分片写一次, 含该分片内所有标的事件)
    shard_rows: list[dict] = []

    for k, sym in enumerate(syms):
        # 分片模式: 已完成的分片直接跳过 (可续跑)
        if shard_dir:
            shard = shard_dir / f"shard_{k // shard_size:04d}.parquet"
            if args.resume and shard.exists():
                try:
                    all_rows.extend(pl.read_parquet(shard).to_dicts())
                    continue
                except Exception:  # noqa: BLE001
                    pass
        g = df.filter(pl.col("symbol") == sym)
        if g.height < WINDOW + 45:
            continue
        rows = scan_breakouts_one(g, start, profile=args.profile)
        all_rows.extend(rows)
        if shard_dir:
            shard_rows.extend(rows)
        if shard_dir and (k + 1) % shard_size == 0:
            shard = shard_dir / f"shard_{k // shard_size:04d}.parquet"
            # ⚠️ 必须写 shard_rows (本分片累计), 不是 rows (只有最后一个标的的)
            pl.DataFrame(shard_rows, schema=_SHARD_SCHEMA).write_parquet(shard)
            print(f"  {k+1}/{len(syms)}, 事件 {len(all_rows)}, "
                  f"{time.time()-t0:.0f}s → {shard.name} ({len(shard_rows)} 行)", flush=True)
            shard_rows = []
        elif (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(syms)}, breakout 事件 {len(all_rows)}, "
                  f"{time.time()-t0:.0f}s", flush=True)

    # 收尾: 不足一个整分片的剩余行
    if shard_dir and shard_rows:
        shard = shard_dir / f"shard_{k // shard_size:04d}.parquet"
        pl.DataFrame(shard_rows, schema=_SHARD_SCHEMA).write_parquet(shard)
        print(f"  收尾 {len(shard_rows)} 行 → {shard.name}", flush=True)

    res = pl.DataFrame(all_rows) if all_rows else pl.DataFrame()
    print(f"\n完成 {time.time()-t0:.0f}s, breakout 事件 {res.height} 条")
    if not res.is_empty():
        print(res.group_by(["direction", "scale"]).agg(pl.len().alias("n")).sort("scale"))
        print("\n按形态:")
        print(res.group_by("pattern").agg(pl.len().alias("n")).sort("n", descending=True))
        print("\n放量确认比例:", round(res["volume_confirmed"].mean(), 3))

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / f"{args.scope}_breakouts.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(out)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()

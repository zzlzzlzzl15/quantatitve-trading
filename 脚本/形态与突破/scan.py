"""全市场 / 板块形态扫描器 —— 把检测器接到真实 OHLCV 数据上。

流程:
  1. 读取日K parquet (个股用 TSP enriched, 板块用 data/sector_index/daily.parquet)
  2. 逐标的计算枢轴点 (pivots.find_pivots)
  3. 对每个标的跑注册表里的全部形态检测器
  4. 输出当日形态命中: symbol/date/形态/方向/质量分/关键点

用法:
  .venv/bin/python -m quantlab.patterns.scan --scope stock --date 2026-11-28
  .venv/bin/python -m quantlab.patterns.scan --scope sector
  .venv/bin/python -m quantlab.patterns.scan --scope stock --key latent_bottom
  .venv/bin/python -m quantlab.patterns.scan --scope stock --out reports/patterns/2026-11-28.parquet

时点纪律: 所有判定只用截至 date 的数据; 形态识别日的确认延迟由枢轴点
confirmed_at 体现。输出后, 调用方按 T+1 成交。
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.pivots import PIVOT_HIGH, PIVOT_LOW, find_pivots  # noqa: E402
from quantlab.patterns.registry import BOTTOM_KEYS, REGISTRY, VOLUME_KEYS  # noqa: E402
from quantlab.patterns.detectors.double import detect_double  # noqa: E402
from quantlab.patterns.detectors.head_shoulder import detect_head_shoulder  # noqa: E402
from quantlab.patterns.detectors.triple import detect_triple  # noqa: E402
from quantlab.patterns.detectors.cup_handle import detect_cup_handle  # noqa: E402
from quantlab.patterns.detectors.latent import detect_latent_bottom, detect_rounding  # noqa: E402
from quantlab.patterns.detectors.base import (  # noqa: E402
    ASCENDING_TRIANGLE, CUP_HANDLE, DESCENDING_TRIANGLE, DOUBLE_BOTTOM,
    DOUBLE_TOP, FALLING_WEDGE, HEAD_SHOULDER_BOTTOM, INVERSE_HEAD_SHOULDER,
    INVERTED_V_REVERSAL, LATENT_BOTTOM, RISING_WEDGE, ROUNDING_BOTTOM,
    ROUNDING_TOP, TRIPLE_BOTTOM, TRIPLE_TOP, V_REVERSAL,
)

# 不依赖枢轴点的形态 —— 签名是 (closes, highs, lows, volumes, *, key)
# ⚠️ 三角形/楔形**需要**枢轴点 (用枢轴点拟合两条边线), 不要放进这里
NON_PIVOT_KEYS = frozenset({V_REVERSAL, INVERTED_V_REVERSAL})

# 三角形 / 楔形: 需要枢轴点, 但级别固定 (不走跨度区间判定)
TRIANGLE_KEYS = frozenset({
    ASCENDING_TRIANGLE, DESCENDING_TRIANGLE, RISING_WEDGE, FALLING_WEDGE,
})

DATA = ROOT / "external" / "tick-stock-panel" / "data"
SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"


def load_stock_bars(end: date, lookback: int = 320) -> pl.DataFrame:
    """读取个股日K (前复权 close/open/high/low + amount), 只取 end 前 lookback 根。"""
    files = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    frames = []
    cutoff = end.isoformat()
    for f in files:
        d = f.parent.name.split("=")[1]
        if d <= cutoff:
            frames.append(pl.read_parquet(f, columns=[
                "symbol", "date", "open", "high", "low", "close", "amount"]))
    df = pl.concat(frames, how="diagonal_relaxed")
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))
    df = df.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    df = df.sort(["symbol", "date"])
    # 每标的只保留最后 lookback 根
    df = df.with_columns(pl.int_range(pl.len()).over("symbol").alias("_i"))
    df = df.filter(pl.col("_i") >= pl.col("_i").max().over("symbol") - lookback).drop("_i")
    return df


def load_sector_bars(end: date | None = None) -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET)
    df = df.rename({"thscode": "symbol"})
    if end is not None:
        df = df.filter(pl.col("date") <= end)
    return df.select(["symbol", "date", "open", "high", "low", "close", "volume"]) \
        .with_columns([pl.col("date").cast(pl.Date), pl.lit(None).alias("amount")]) \
        .sort(["symbol", "date"])


def run_detectors(key: str, closes, highs, lows, vols, plow, phigh,
                 atr_now: float | None = None, profile: str = "default",
                 opens=None) -> object:
    """派发到具体检测器。

    atr_now: 预计算好的 ATR (序列级量), 传入可避免每个切点重算 ATR 序列
             (回溯性能瓶颈之一: atr_series 曾占 2.3s/板块)。
    profile: 参数档位 (见 脚本/形态与突破/detectors/profiles.py):
             "default" = v1 原口径, "wide" = v2 召回层的宽松几何。
    opens: 开盘价序列 —— V 形反转等需要开收盘价的形态使用。
           不提供时检测器回退到"前收近似"。
    """
    from quantlab.patterns.detectors.profiles import params_for
    p = params_for(profile, key)

    # ── 非枢轴类: V 形反转 ──
    # 签名 (closes, highs, lows, volumes=None, *, key, ...) —— 不吃枢轴点也不吃 opens
    if key in NON_PIVOT_KEYS:
        from quantlab.patterns.detectors.v_reversal import detect_v_reversal
        return detect_v_reversal(closes, highs, lows, vols, key=key, atr_now=atr_now, **p)

    # ── 三角形 / 楔形: 需要枢轴点拟合边线, 但级别固定 (跨度区间不适用) ──
    if key in TRIANGLE_KEYS:
        from quantlab.patterns.detectors.triangles import (
            detect_ascending_triangle,
            detect_descending_triangle,
            detect_falling_wedge,
            detect_rising_wedge,
        )
        fn = {
            ASCENDING_TRIANGLE: detect_ascending_triangle,
            DESCENDING_TRIANGLE: detect_descending_triangle,
            RISING_WEDGE: detect_rising_wedge,
            FALLING_WEDGE: detect_falling_wedge,
        }[key]
        return fn(closes, highs, lows, plow, phigh, key=key, **p)

    if key == DOUBLE_BOTTOM:
        return detect_double(closes, highs, lows, plow, phigh, key=DOUBLE_BOTTOM,
                             atr_now=atr_now, **p)
    if key == DOUBLE_TOP:
        return detect_double(closes, highs, lows, plow, phigh, key=DOUBLE_TOP,
                             atr_now=atr_now, **p)
    if key == HEAD_SHOULDER_BOTTOM:
        return detect_head_shoulder(closes, highs, lows, plow, phigh,
                                    key=HEAD_SHOULDER_BOTTOM, atr_now=atr_now, **p)
    if key == INVERSE_HEAD_SHOULDER:
        return detect_head_shoulder(closes, highs, lows, plow, phigh,
                                    key=INVERSE_HEAD_SHOULDER, atr_now=atr_now, **p)
    if key == TRIPLE_BOTTOM:
        return detect_triple(closes, highs, lows, plow, phigh, key=TRIPLE_BOTTOM,
                             atr_now=atr_now, **p)
    if key == TRIPLE_TOP:
        return detect_triple(closes, highs, lows, plow, phigh, key=TRIPLE_TOP,
                             atr_now=atr_now, **p)
    if key == CUP_HANDLE:
        return detect_cup_handle(closes, highs, lows, phigh, plow, **p)
    if key == LATENT_BOTTOM:
        return detect_latent_bottom(closes, highs, lows, vols, **p)
    if key == ROUNDING_BOTTOM:
        return detect_rounding(closes, highs, lows, vols, key=ROUNDING_BOTTOM, **p)
    if key == ROUNDING_TOP:
        return detect_rounding(closes, highs, lows, vols, key=ROUNDING_TOP, **p)
    raise ValueError(key)


def scan_symbol(sym: str, g: pl.DataFrame, keys: list[str], pivot_left: int,
                pivot_right: int) -> list[dict]:
    closes = g["close"].to_list()
    highs = g["high"].to_list()
    lows = g["low"].to_list()
    vols = (g["volume"].to_list() if "volume" in g.columns else
            g["amount"].to_list() if "amount" in g.columns else [])
    if len(closes) < 30:
        return []

    pv = find_pivots(g.rename({"symbol": "_s"}) if False else
                     g.with_columns(pl.lit(sym).alias("symbol")),
                     left=pivot_left, right=pivot_right)
    plow = [i for i, t in enumerate(pv["pivot"].to_list()) if t == PIVOT_LOW]
    phigh = [i for i, t in enumerate(pv["pivot"].to_list()) if t == PIVOT_HIGH]

    rows = []
    for key in keys:
        hit = run_detectors(key, closes, highs, lows, vols, plow, phigh)
        if hit.found:
            rows.append({
                "symbol": sym,
                "date": g["date"][-1],
                "pattern": key,
                "name": REGISTRY[key].name,
                "direction": REGISTRY[key].direction,
                "quality": round(float(hit.quality), 4),
                "neckline": hit.neckline,
                "target": hit.target,
                "n_points": len(hit.points),
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["stock", "sector"], default="stock")
    ap.add_argument("--date", default=None, help="扫描截止日 YYYY-MM-DD (默认最新)")
    ap.add_argument("--key", default=None, help="只扫某一个形态键")
    ap.add_argument("--pivot-left", type=int, default=3)
    ap.add_argument("--pivot-right", type=int, default=5)
    ap.add_argument("--min-quality", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    keys = [args.key] if args.key else list(REGISTRY.keys())
    end = date.fromisoformat(args.date) if args.date else None

    t0 = time.time()
    if args.scope == "stock":
        df = load_stock_bars(end or date.today())
    else:
        df = load_sector_bars(end)
    if end is None:
        end = df["date"].max()
    print(f"{args.scope}: {df['symbol'].n_unique()} 标的, {df.height} 行, 截至 {end}", flush=True)

    all_rows = []
    syms = df["symbol"].unique().sort().to_list()
    if args.limit:
        syms = syms[:args.limit]
    for k, sym in enumerate(syms):
        g = df.filter(pl.col("symbol") == sym)
        if g["date"][-1] != end:
            continue
        all_rows.extend(scan_symbol(sym, g, keys, args.pivot_left, args.pivot_right))
        if (k + 1) % 500 == 0:
            print(f"  {k+1}/{len(syms)}, 命中 {len(all_rows)}", flush=True)

    res = pl.DataFrame(all_rows) if all_rows else pl.DataFrame()
    if not res.is_empty():
        res = res.filter(pl.col("quality") >= args.min_quality)
        res = res.sort(["direction", "quality"], descending=[False, True])

    print(f"\n扫描完成 {time.time()-t0:.0f}s, 命中 {res.height} 条")
    if not res.is_empty():
        pl.Config.set_tbl_rows(40)
        print(res.group_by("pattern").agg(pl.len().alias("n")).sort("n", descending=True))
        print("\n质量分前 20:")
        print(res.head(20).select(["symbol", "name", "direction", "quality", "date"]))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        res.write_parquet(out)
        print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

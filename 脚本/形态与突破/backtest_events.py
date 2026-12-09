"""历史形态回溯器 —— 全历史逐日识别形态, 为事件检验提供数据。

用途 (P5): 检验"形态状态"是否携带信息。既有统计已证明"形态命中后 T+1 追入超额为负",
所以本脚本不把形态当买点, 而是产出**形态事件面板**, 供后续分析:
  - 处于底部形态中的标的, 未来 10/20 日相对全市场的强度
  - 处于顶部形态中的标的, 未来收益是否显著更差 (→ 可作回避过滤)
  - 形态质量分与未来收益是否单调

时点纪律 (关键)
----------------
枢轴点需要右侧 `right` 根确认, 因此在第 end 日只能使用
**confirmed_at <= end** 的枢轴点 —— 否则就用到了未来信息。
本模块用 `confirmed_at` 过滤, 保证每个历史切点都只用当时可知的信息。

用法:
  .venv/bin/python -m quantlab.patterns.backtest_events --scope stock --start 2015-01-01
  .venv/bin/python -m quantlab.patterns.backtest_events --scope sector --workers 8
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.pivots import PIVOT_HIGH, PIVOT_LOW, find_pivots  # noqa: E402
from quantlab.patterns.registry import REGISTRY  # noqa: E402
from quantlab.patterns.scan import run_detectors  # noqa: E402

DATA = ROOT / "external" / "tick-stock-panel" / "data"
SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
WINDOW = 200          # 检测窗口根数
PIVOT_LEFT = 3
PIVOT_RIGHT = 5


def load_stock_bars(start: date) -> pl.DataFrame:
    files = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    frames = []
    for f in files:
        d = f.parent.name.split("=")[1]
        if d >= start.isoformat():
            frames.append(pl.read_parquet(f, columns=[
                "symbol", "date", "open", "high", "low", "close", "amount"]))
    df = pl.concat(frames, how="diagonal_relaxed")
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))
    df = df.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    return df.sort(["symbol", "date"])


def load_index_bars(symbols: list[str] | None = None) -> pl.DataFrame:
    """三大指数日线 (上证/深证/创业板) —— 供大盘形态扫描用。

    指数数据在 TSP 的 kline_index_daily 分区里 (与板块的 sector_index 不同源),
    按 date 分区存储, 每个分区几行。
    """
    import glob

    root = ROOT / "external" / "tick-stock-panel" / "data" / "kline_index_daily"
    want = symbols or ["000001.SH", "399001.SZ", "399006.SZ"]
    frames = []
    for path in sorted(glob.glob(str(root / "date=*" / "part.parquet"))):
        try:
            d = pl.read_parquet(
                path, columns=["symbol", "date", "open", "high", "low", "close", "volume"]
            )
        except Exception:  # noqa: BLE001 — 分区可能缺列或损坏, 跳过
            continue
        frames.append(d.filter(pl.col("symbol").is_in(want)))
    if not frames:
        return pl.DataFrame()
    return (pl.concat(frames, how="diagonal_relaxed")
            .with_columns(pl.col("date").cast(pl.Date))
            .sort(["symbol", "date"]))


def load_sector_bars() -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET).rename({"thscode": "symbol"})
    return df.select(["symbol", "date", "open", "high", "low", "close", "volume"]) \
        .with_columns(pl.col("date").cast(pl.Date)) \
        .sort(["symbol", "date"])


def scan_one_symbol(g: pl.DataFrame, keys: list[str], start_date) -> list[dict]:
    """对单个标的逐日回溯形态。"""
    closes = g["close"].to_list()
    highs = g["high"].to_list()
    lows = g["low"].to_list()
    has_vol = "volume" in g.columns
    vols = g["volume"].to_list() if has_vol else (
        g["amount"].to_list() if "amount" in g.columns else [])
    dates = g["date"].to_list()
    n = len(closes)
    if n < WINDOW + 5:
        return []

    pv = find_pivots(g.with_columns(pl.lit("x").alias("symbol")),
                     left=PIVOT_LEFT, right=PIVOT_RIGHT)
    types = pv["pivot"].to_list()
    confs = pv["confirmed_at"].to_list()
    plow = [(i, confs[i]) for i in range(n) if types[i] == PIVOT_LOW]
    phigh = [(i, confs[i]) for i in range(n) if types[i] == PIVOT_HIGH]

    rows = []
    keys_list = list(keys)

    prev_found: set[str] = set()
    quality_of: dict[str, float] = {}
    for end in range(WINDOW, n):
        if dates[end] < start_date:
            continue
        s = end - WINDOW + 1
        # 只用截至 end 已确认的枢轴点 (防未来数据)
        pl_w = [i - s for i, cf in plow if cf <= end and i >= s]
        ph_w = [i - s for i, cf in phigh if cf <= end and i >= s]

        seg_c = closes[s:end + 1]
        seg_h = highs[s:end + 1]
        seg_l = lows[s:end + 1]
        seg_v = vols[s:end + 1] if vols else []
        cur_found = set()
        for key in keys_list:
            try:
                hit = run_detectors(key, seg_c, seg_h, seg_l, seg_v, pl_w, ph_w)
            except (IndexError, KeyError, ValueError):
                continue
            if hit.found:
                cur_found.add(key)
                quality_of[key] = round(float(hit.quality), 4)

        # 边沿触发: 只记录首次成立日
        for key in keys_list:
            if key in cur_found and key not in prev_found:
                rows.append({
                    "symbol": g["symbol"][0],
                    "date": dates[end],
                    "pattern": key,
                    "direction": REGISTRY[key].direction,
                    "quality": quality_of.get(key, 0.0),
                })
        prev_found = cur_found
    return rows


def _worker(args_tuple):
    """多进程 worker: 独立按标的读取日K分区, 处理一批标的。

    不共享全量 DataFrame (1196 万行 × 8 进程会内存爆), 而是每个 worker
    只读自己负责的 symbol 在目标日期范围内的分区数据。
    """
    syms, keys, start, W, scope = args_tuple
    if scope == "stock":
        df = load_stock_bars_for_symbols(syms, start)
    else:
        df = load_sector_bars()
        df = df.filter(pl.col("symbol").is_in(syms))
    out = []
    for sym in syms:
        g = df.filter(pl.col("symbol") == sym)
        if g.height < W + 5:
            continue
        out.extend(scan_one_symbol(g, keys, start))
    return out


def load_stock_bars_for_symbols(syms: list[str], start: date) -> pl.DataFrame:
    """只读给定标的在目标日期范围内的日K (worker 专用, 省内存)。"""
    files = sorted((DATA / "kline_daily_enriched").glob("date=*/part.parquet"))
    frames = []
    start_iso = start.isoformat()
    for f in files:
        d = f.parent.name.split("=")[1]
        if d >= start_iso:
            # 用 polars 谓词下推, 只读需要的 symbol
            frames.append(pl.scan_parquet(f).filter(
                pl.col("symbol").is_in(syms)).select([
                    "symbol", "date", "open", "high", "low", "close", "amount"]).collect())
    if not frames:
        return pl.DataFrame(schema={
            "symbol": pl.Utf8, "date": pl.Date, "open": pl.Float64,
            "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
            "amount": pl.Float64})
    df = pl.concat(frames, how="diagonal_relaxed")
    df = df.filter(pl.col("symbol").str.contains(r"^[0-9]{6}\.(SH|SZ|BJ)$"))
    df = df.with_columns(pl.col("date").cast(pl.Utf8).str.to_date())
    return df.sort(["symbol", "date"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["stock", "sector"], default="sector")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--key", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="并行进程数")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    keys = [args.key] if args.key else list(REGISTRY.keys())
    start = date.fromisoformat(args.start)

    t0 = time.time()
    if args.scope == "stock":
        df = load_stock_bars(start)
    else:
        df = load_sector_bars()
    if end_max := (df["date"].max()):
        end = end_max
    else:
        end = date.today()
    print(f"{args.scope}: {df['symbol'].n_unique()} 标的, {df.height} 行, 截至 {end}",
          flush=True)

    syms = df["symbol"].unique().sort().to_list()
    if args.limit:
        syms = syms[:args.limit]

    all_rows: list[dict] = []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        chunk = max(1, len(syms) // (args.workers * 4))
        batches = [(syms[i:i + chunk], keys, start, WINDOW, args.scope)
                   for i in range(0, len(syms), chunk)]
        print(f"  {args.workers} 进程, {len(batches)} 批", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for k, part in enumerate(pool.map(_worker, batches)):
                all_rows.extend(part)
                print(f"  批 {k+1}/{len(batches)}, 累计 {len(all_rows)}, "
                      f"{time.time()-t0:.0f}s", flush=True)
    else:
        for k, sym in enumerate(syms):
            g = df.filter(pl.col("symbol") == sym)
            if g.height < WINDOW + 5:
                continue
            all_rows.extend(scan_one_symbol(g, keys, start))
            if (k + 1) % 50 == 0:
                print(f"  {k+1}/{len(syms)}, 命中 {len(all_rows)}, "
                      f"{time.time()-t0:.0f}s", flush=True)

    res = pl.DataFrame(all_rows) if all_rows else pl.DataFrame(
        schema={"symbol": pl.Utf8, "date": pl.Date, "pattern": pl.Utf8,
                 "direction": pl.Utf8, "quality": pl.Float64})
    print(f"\n完成 {time.time()-t0:.0f}s, 事件 {res.height} 条")
    if not res.is_empty():
        print(res.group_by(["direction", "pattern"]).agg([
            pl.len().alias("n"),
            pl.col("quality").mean().round(3).alias("avg_q"),
        ]).sort(["direction", "n"], descending=[False, True]))

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "pattern_events" / f"{args.scope}_events.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(out)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()

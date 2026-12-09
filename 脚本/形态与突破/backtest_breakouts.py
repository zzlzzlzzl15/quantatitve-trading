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
  .venv/bin/python -m quantlab.patterns.backtest_breakouts --scope sector
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.pivots import PIVOT_HIGH, PIVOT_LOW, find_pivots  # noqa: E402
from quantlab.patterns.scan import run_detectors  # noqa: E402
from quantlab.patterns.detectors.base import DIRECTION  # noqa: E402
from quantlab.patterns.detectors.breakout import (  # noqa: E402
    SCALE_PARAMS, find_breakout,
)
from quantlab.patterns.backtest_events import (  # noqa: E402
    WINDOW, load_index_bars, load_sector_bars, load_stock_bars,
)

# 参与颈线突破检验的形态 (有明确颈线的几何形态)

BREAKOUT_PATTERNS = (
    # ── 枢轴点类 (需要 has_new_pivot 才检测, 级别由跨度区间判定) ──
    "double_bottom", "double_top",
    "head_shoulder_bottom", "inverse_head_shoulders",
    "triple_bottom", "triple_top",
    "cup_handle",
    "rounding_bottom", "rounding_top",
    "latent_bottom",
    # ── 非枢轴类 (每根 K 线都可能成立, 级别固定) ──
    "v_reversal", "inverted_v_reversal",
    "ascending_triangle", "descending_triangle",
    "rising_wedge", "falling_wedge",
)

# 不依赖枢轴点的形态 —— 必须**每根 K 线**都检测, 否则只在"有新枢轴的日子"
# 才检测会漏掉大部分成立日。
NON_PIVOT_PATTERNS = frozenset({"v_reversal", "inverted_v_reversal"})

# 三角形 / 楔形: **需要**枢轴点 (拟合两条边线), 但级别由形态类型固定,
# 不走跨度区间判定 —— 它们的跨度语义与反转形态不同。
FIXED_SCALE_PATTERNS = {
    "v_reversal": "minor", "inverted_v_reversal": "minor",
    "ascending_triangle": "minor", "descending_triangle": "minor",
    "rising_wedge": "minor", "falling_wedge": "minor",
}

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
    # 可信度分项 (JSON 字符串, 便于落 parquet 又能还原)
    "quality_components": pl.Utf8,
    # 突破当日的实际颈线价 (斜颈线时与 neckline 不同)
    "neckline_at_breakout": pl.Float64,
    # 形态构成点 (K 线图标注用): JSON 字符串, 每项 {date, price, role}
    "points": pl.Utf8,
    # 颈线斜率 (每根 K 线的价格变动绝对值; 水平形态为 0)
    "neckline_slope": pl.Float64,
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
    from quantlab.patterns import geometry as _G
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
                # 非枢轴形态必须每根 K 线都检测 (它们不依赖枢轴确认)
                if has_new_pivot or key in NON_PIVOT_PATTERNS:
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
                # ── 级别判定 ──
                # 枢轴类: 跨度必须落在该级别的区间内 (否则属于别的级别)
                # 非枢轴类: 级别由形态类型固定 (V形跨度短, 走跨度区间会被全滤掉)
                if key in FIXED_SCALE_PATTERNS:
                    scale = FIXED_SCALE_PATTERNS[key]
                else:
                    idxs = [p["idx"] for p in hit.points]
                    span = (max(idxs) - min(idxs)) if idxs else 0
                    if span < params["min_span"] or span > params["max_span"]:
                        continue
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
                    scale_override=scale if key in FIXED_SCALE_PATTERNS else None,
                    # 斜颈线: 三角形/楔形的突破基准线可能是斜线
                    neckline_slope=float((hit.meta or {}).get("neckline_slope", 0.0) or 0.0),
                )
                if ev is not None:
                    # ── 形态构成点 (K 线图标注用) ──
                    # 检测器的 hit.points 里 idx 是**窗口内相对索引** (相对 s = end-WINDOW+1),
                    # 必须转成**绝对日期**才能落盘 —— 否则前端没法在 K 线上定位。
                    # 同时把 price 换成该日的实际 high/low (检测器用的是极值点的 high/low,
                    # 与 K 线的 high/low 一致, 保留即可)。
                    point_rows = []
                    for pt in (hit.points or []):
                        p_idx = int(pt.get("idx", -1))
                        abs_idx = s + p_idx
                        if abs_idx < 0 or abs_idx >= len(dates):
                            continue
                        p_date = dates[abs_idx]
                        point_rows.append({
                            # ⚠️ date 要转成 ISO 字符串 —— datetime.date 不能直接 JSON 序列化
                            "date": p_date.isoformat() if hasattr(p_date, "isoformat") else str(p_date),
                            "price": round(float(pt.get("price", 0.0)), 4),
                            "role": str(pt.get("role", "")),
                        })
                    point_rows.sort(key=lambda x: x["date"])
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
                        "quality_components": json.dumps(
                            dict(getattr(hit, "quality_components", {}) or {}),
                            ensure_ascii=False),
                        "neckline_at_breakout": (
                            round(ev.neckline_at_breakout, 4)
                            if ev.neckline_at_breakout is not None else None
                        ),
                        # 构成点: JSON 字符串, 每项 {date, price, role}
                        "points": json.dumps(point_rows, ensure_ascii=False),
                        # 颈线在形态末端的斜率 (中继形态用; 水平形态为 0)
                        "neckline_slope": round(
                            float((hit.meta or {}).get("neckline_slope", 0.0) or 0.0), 6),
                    })
            prev = cur
    return rows


def _worker_scan(task) -> list[dict]:
    """并行 worker: 自己取数据 (df 太大不适合 pickle), 扫一批板块。"""
    syms, start_str, profile, scope = task
    from datetime import date as _date
    start = _date.fromisoformat(start_str)
    if scope == "sector":
        df = load_sector_bars()
    elif scope == "index":
        df = load_index_bars()
    else:
        df = load_stock_bars(start)
    rows: list[dict] = []
    for sym in syms:
        g = df.filter(pl.col("symbol") == sym)
        if g.height < WINDOW + 45:
            continue
        try:
            rows.extend(scan_breakouts_one(g, start, profile=profile))
        except Exception as exc:  # noqa: BLE001
            print(f"  [worker] {sym} 失败: {type(exc).__name__}: {exc}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["sector", "stock", "index"], default="sector",
                    help="index=三大指数 (大盘形态), sector=板块, stock=个股")
    ap.add_argument("--start", default="2021-12-01")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard-dir", default=None,
                    help="分片落盘目录: 每批写一个 parquet 分片, 中断可续跑")
    ap.add_argument("--resume", action="store_true", help="跳过已完成分片")
    ap.add_argument("--offset", type=int, default=0,
                    help="跳过前 N 个标的 (配合 --limit 做 shell 分片并行)")
    ap.add_argument("--workers", type=int, default=1,
                    help="并行进程数 (已知在 macOS 上 spawn 死锁, 建议用 shell 分片代替)")
    ap.add_argument("--profile", default="default",
                    choices=["default", "wide"],
                    help="检测器参数档位: default = v1 原口径; wide = v2 召回层 (宽松几何)")
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    t0 = time.time()
    if args.scope == "sector":
        df = load_sector_bars()
    elif args.scope == "index":
        df = load_index_bars()
    else:
        df = load_stock_bars(start)
    syms = df["symbol"].unique().sort().to_list()
    if args.offset:
        syms = syms[args.offset:]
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

    # ── 并行: 板块之间互相独立, 用进程池并行扫描 ──
    # 三角形/楔形检测约 5~25 ms/次 (其它形态 0.1~0.2 ms), 单核 710 板块
    # 约 6.5 小时; 8 进程约 50 分钟。
    # 每个 worker 自己取数据 (df 太大不适合 pickle 传参)。
    if args.workers > 1:
        import multiprocessing as mp
        n_w = min(args.workers, len(syms))
        print(f"并行扫描: {n_w} 进程", flush=True)
        # 按板块分块, 每块内串行 (减少进程间通信)
        chunk = max(1, len(syms) // (n_w * 4))
        tasks = [
            (syms[i:i + chunk], str(start), args.profile, args.scope)
            for i in range(0, len(syms), chunk)
        ]
        # ⚠️ 必须用 spawn 而不是默认的 fork:
        #    Polars 的线程池在 fork 后会死锁 —— 实测 8 个 worker 全部卡在
        #    import/读数据阶段 (`-c from`), 主进程 0% CPU, 永不返回。
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            for done, rows in enumerate(pool.imap_unordered(_worker_scan, tasks), 1):
                all_rows.extend(rows)
                if done % 10 == 0 or done == len(tasks):
                    print(f"  块 {done}/{len(tasks)}, 事件 {len(all_rows)}, "
                          f"{time.time()-t0:.0f}s", flush=True)
        syms = []  # 主循环不再处理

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
    if not res.is_empty():
        # ⚠️ 去重: 三个级别 (minor/major/grand) 各自独立扫描, 同一个形态可能在
        #    多个级别都成立 → 同一个 (板块, 突破日, 形态) 产出多条**完全相同**的
        #    记录 (实测 8,494 组重复, 占 9.8%)。
        #    保留形态跨度最接近该级别中值的记录 (即"最贴合这个级别"的那条),
        #    并把它实际用的级别写进 scale —— 不能标成固定级别, 否则语义错误。
        def _pick(df: pl.DataFrame) -> pl.DataFrame:
            spans = {"minor": (10, 30), "major": (30, 90), "grand": (90, 250)}
            df = df.with_columns(
                pl.col("scale").replace({k: v[0] for k, v in spans.items()}).cast(pl.Int64).alias("_lo"),
                pl.col("scale").replace({k: v[1] for k, v in spans.items()}).cast(pl.Int64).alias("_hi"),
            )
            df = df.with_columns(
                pl.min_horizontal(pl.col("_hi"), pl.col("_hi")).alias("_x"),
            )
            df = df.with_columns(
                (pl.col("neckline") - pl.col("breakout_price")).abs().alias("_dummy")
            )
            # 用形态跨度 (wait_days + 形成日到突破日) 无法直接算, 改用
            # "突破日距形成日" 越接近该级别中值越好
            df = df.with_columns(
                pl.when(pl.col("scale") == "minor").then(pl.lit(20))
                  .when(pl.col("scale") == "major").then(pl.lit(60))
                  .otherwise(pl.lit(170)).alias("_target_span")
            )
            df = df.with_columns(
                (pl.col("wait_days").fill_null(0) - pl.col("_target_span")).abs().alias("_dev")
            )
            out = (df.sort("_dev").group_by(["symbol", "breakout_date", "pattern"])
                     .first().drop(["_lo", "_hi", "_x", "_dummy", "_target_span", "_dev"]))
            return out
        before = res.height
        res = _pick(res)
        print(f"  去重: {before} → {res.height} 行 (删除 {before - res.height} 条重复)")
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

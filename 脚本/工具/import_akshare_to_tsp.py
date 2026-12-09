#!/usr/bin/env python3
"""把 akshare 日线 CSV 移植进 TSP 的 parquet 数据目录。

源数据 (data/akshare_cn_1d/<market><code>.csv)
  列: date,open,high,low,close,volume,vwap,factor
  约定 (见 脚本/工具/fetch_akshare_data.py):
    factor       = 前复权因子, 原始价 / factor = 前复权价
    OHLC         = 前复权价
    vwap         = 成交额/成交量 再做同样复权
    volume       = 成交量(股)
  文件名小写前缀 (sz/sh/bj) = 个股; 大写前缀 (SH/SZ) = 指数。

目标 (TSP data_dir)
  kline_daily/date=YYYY-MM-DD/part.parquet           原始(不复权) OHLCV + amount + quote_ts
  kline_daily_enriched/date=YYYY-MM-DD/part.parquet  前复权 OHLCV + raw_* + 连板状态
  kline_index_daily/ kline_index_enriched/           同上, 指数
  instruments/ instruments_index/                    symbol,name,code,exchange

价格口径与 TSP 对齐 (app/indicators/pipeline.py ENRICHED_COLUMNS):
  open/high/low/close = 前复权价;  raw_close/raw_high/raw_low = 未复权原始价。
  pipeline 用 close/raw_close 的比值还原交易所生效价做涨跌停判定,
  两者必须来自同一复权口径 —— 这里原始价 = 前复权价 * factor, 天然自洽。

用法:
  python 脚本/工具/import_akshare_to_tsp.py --limit 50     # 小样本验证
  python 脚本/工具/import_akshare_to_tsp.py                 # 全量
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
DEFAULT_SRC = ROOT / "data" / "akshare_cn_1d"
DEFAULT_DST = ROOT / "external" / "tick-stock-panel" / "data"
TSP_ROOT = ROOT / "external" / "tick-stock-panel"

# 复用 TSP 官方涨跌停口径 (与 backend/app/indicators/pipeline.py compute_limit_signals 同源)。
_MARKET_PKG = TSP_ROOT / "packages" / "tivelo-market-cn" / "src"
if _MARKET_PKG.is_dir() and str(_MARKET_PKG) not in sys.path:
    sys.path.insert(0, str(_MARKET_PKG))

try:
    from tivelo_market_cn.legacy.price_limits import (
        no_limit_window_days,
        no_limit_window_margin_days,
        polars_limit_price,
        polars_price_limit_pct,
    )

    _HAS_OFFICIAL_LIMITS = True
except ImportError:  # pragma: no cover - 脱离 TSP 仓库时降级
    _HAS_OFFICIAL_LIMITS = False

# 全局契约: TSP 日 K 的 volume 单位是「手」(1 手 = 100 股), amount 单位是元。
SHARES_PER_HAND = 100

# 文件名前缀 → 交易所后缀; 大写前缀代表指数。
# 键统一小写: 文件名用小写前缀 (bj/sh/sz) 表个股, 大写 (SH/SZ) 表指数。
MARKETS = {"sh": "SH", "sz": "SZ", "bj": "BJ"}

# 涨跌停幅度 (不含 ST 5%, 我们没有 ST 标记): 创业板/科创板 20%, 北交所 30%, 其余 10%
CYBER_20 = ("300", "301", "688", "689")
BJ_30 = ("43", "83", "87", "88", "920")

CLOSE_HOUR = 15


def log(msg: str) -> None:
    print(f"[import] {msg}", flush=True)


def classify(path: Path) -> tuple[str, str] | None:
    """文件名 → (symbol, kind); kind ∈ {stock, index}。无法识别返回 None。"""
    stem = path.stem
    if len(stem) < 8:
        return None
    prefix = stem[:2]
    code = stem[2:]
    if prefix.lower() not in MARKETS or not code.isdigit() or len(code) != 6:
        return None
    exchange = MARKETS[prefix.lower()]
    kind = "index" if prefix.isupper() else "stock"
    return f"{code}.{exchange}", kind


def limit_pct_expr() -> pl.Expr:
    """涨跌停幅度 (官方口径)。无官方包时退化为按板块静态判定。"""
    if _HAS_OFFICIAL_LIMITS:
        # ST 标记来自当前股票名 (历史 ST 状态不可回推, 已知误差)
        return polars_price_limit_pct(
            pl.col("symbol"), pl.col("date"), pl.col("_is_st")
        )
    code = pl.col("code")
    is_growth = code.str.contains(f"^({'|'.join(CYBER_20)})")
    is_star = code.str.contains("^(688|689)")
    is_bj = code.str.contains("^(43|83|87|88|920)")
    return (
        pl.when(is_growth | is_star).then(0.20)
        .when(is_bj).then(0.30)
        .otherwise(0.10)
        .cast(pl.Float64)
    )


def limit_price_expr(prev_col: str, pct_col: str, *, up: bool) -> pl.Expr:
    """涨跌停判定价 (交易所四舍五入到分, 与官方整数分算术一致)。"""
    if _HAS_OFFICIAL_LIMITS:
        return polars_limit_price(pl.col(prev_col), pl.col(pct_col), up=up)
    sign = 1 if up else -1
    return ((pl.col(prev_col) * (1 + sign * pl.col(pct_col))) * 100 + 0.5).floor() / 100


def add_run_length(df: pl.DataFrame, flag_col: str, out_col: str) -> pl.DataFrame:
    """截至当日的连续 1 游程长度。

    分段口径对齐 TSP compute_limit_signals: 用 `(~flag).cum_sum()` 分段
    (非命中行才推进段号), 再在段内对 flag 做 cum_sum。
    """
    flag = pl.col(flag_col).fill_null(False)
    df = df.with_columns(
        _grp=(~flag).cast(pl.UInt32).cum_sum().over("symbol").alias("_grp")
    )
    df = df.with_columns(
        **{
            out_col: flag.cast(pl.UInt32)
            .cum_sum()
            .over("symbol", "_grp")
            .cast(pl.UInt32)
            .alias(out_col)
        }
    )
    df = df.with_columns(
        **{
            out_col: pl.when(flag)
            .then(pl.col(out_col))
            .otherwise(0)
            .cast(pl.UInt32)
            .alias(out_col)
        }
    )
    return df.drop("_grp")


def build_frames(paths: list[Path]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """读一批 CSV → (长表, 元数据)。"""
    frames: list[pl.DataFrame] = []
    metas: list[dict] = []
    for path in paths:
        info = classify(path)
        if info is None:
            continue
        symbol, kind = info
        code = symbol.split(".")[0]
        try:
            df = pl.read_csv(
                path,
                schema_overrides={
                    "date": pl.String,
                    "open": pl.Float64,
                    "high": pl.Float64,
                    "low": pl.Float64,
                    "close": pl.Float64,
                    "volume": pl.Float64,
                    "vwap": pl.Float64,
                    "factor": pl.Float64,
                },
            )
        except Exception as exc:  # 单文件损坏不该中断整批
            log(f"跳过 {path.name}: {exc}")
            continue
        if df.is_empty():
            continue
        df = df.with_columns(
            pl.lit(symbol).alias("symbol"),
            pl.lit(code).alias("code"),
            pl.lit(kind).alias("kind"),
            pl.col("date").str.to_date("%Y-%m-%d", strict=False).alias("date"),
        )
        # 原始价 = 前复权价 * factor
        df = df.with_columns(
            (pl.col("close") * pl.col("factor")).alias("raw_close"),
            (pl.col("high") * pl.col("factor")).alias("raw_high"),
            (pl.col("low") * pl.col("factor")).alias("raw_low"),
            # open 的原始价必须同样还原 —— 少了它, to_raw_prices 只能用
            # close/raw_close(=1/累积因子) 反推, 方向反了会让高分红老股的
            # 开盘价缩小 10~100 倍 (见 to_raw_prices 注释)。
            (pl.col("open") * pl.col("factor")).alias("raw_open"),
            # 成交额(元) = 复权均价 × 复权因子 × 成交量(股) → 还原真实成交额
            (pl.col("vwap") * pl.col("factor") * pl.col("volume")).alias("amount"),
            # TSP 契约: 成交量单位是「手」(1 手 = 100 股), akshare 是股 → 换算
            (pl.col("volume") / SHARES_PER_HAND).alias("volume"),
        )
        frames.append(
            df.select(
                "symbol", "code", "kind", "date", "open", "high", "low", "close",
                "volume", "amount", "raw_close", "raw_high", "raw_low", "raw_open",
            )
        )
        metas.append({"symbol": symbol, "code": code, "kind": kind})
    if not frames:
        return pl.DataFrame(), pl.DataFrame()
    return pl.concat(frames, how="vertical_relaxed"), pl.DataFrame(metas)


def no_limit_window_table(
    df: pl.DataFrame, listing_override: dict[str, date] | None = None
) -> pl.DataFrame:
    """注册制新股无涨跌幅窗口 (官方 no_limit_window_days 口径)。

    近似上市日 = 数据集内该 symbol 的首个交易日 (akshare 行情自上市首日起),
    官方函数再按制度生效日判断该股是否适用 5 日 / 1 日无涨跌幅窗口。

    listing_override: 显式指定 {symbol: 上市日} 时优先使用 —— 增量补列时若只喂
    局部窗口, 「数据集首行」不再是真实上市日, 会把老股误判成新股而失效涨停判定。
    """
    if listing_override:
        listing = pl.DataFrame(
            {"symbol": list(listing_override), "listing": list(listing_override.values())},
            schema={"symbol": pl.Utf8, "listing": pl.Date},
        )
    else:
        listing = df.group_by("symbol").agg(pl.col("date").min().alias("listing"))
    rows: list[dict] = []
    for symbol, first in zip(
        listing["symbol"].to_list(), listing["listing"].to_list(), strict=True
    ):
        days = no_limit_window_days(symbol, first) if _HAS_OFFICIAL_LIMITS else 0
        until = (
            first + timedelta(days=no_limit_window_margin_days(symbol))
            if days > 0
            else None
        )
        rows.append(
            {
                "symbol": symbol,
                "_no_limit_days": days,
                "_no_limit_until": until,
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.Utf8,
            "_no_limit_days": pl.Int64,
            "_no_limit_until": pl.Date,
        },
    )


def enrich(
    df: pl.DataFrame,
    is_st_map: dict[str, bool],
    listing_override: dict[str, date] | None = None,
) -> pl.DataFrame:
    """补齐 TSP enriched 存储列: 连板状态 / quote_ts / turnover_rate。

    涨跌停与连板口径完全对齐 TSP backend/app/indicators/pipeline.py:
      - 幅度: tivelo_market_cn.legacy.price_limits.polars_price_limit_pct
        (含创业板注册制前 10%、主板 ST 2026-07-06 改 10%、北交所 30%)
      - 判定价: 交易所四舍五入到分 (polars_limit_price), 0.005 容差
      - 昨收: 除权日用除权参考价 = 前复权昨收 / 当日复权比例
      - 连板: (~flag).cum_sum() 分段 + 段内 cum_sum
    """
    df = df.sort(["symbol", "date"])
    if is_st_map:
        df = df.with_columns(
            pl.col("symbol")
            .replace_strict(is_st_map, default=False, return_dtype=pl.Boolean)
            .alias("_is_st")
        )
    else:
        df = df.with_columns(pl.lit(False).alias("_is_st"))
    # 注册制新股无涨跌幅窗口
    df = df.join(no_limit_window_table(df, listing_override), on="symbol", how="left")
    df = df.with_columns(
        (
            (pl.col("date").rank("ordinal").over("symbol") <= pl.col("_no_limit_days"))
            & pl.col("_no_limit_days").fill_null(0).gt(0)
        )
        .fill_null(False)
        .alias("_no_price_limit")
    )
    # 涨跌停幅度
    df = df.with_columns(limit_pct_expr().alias("_limit_pct"))
    # 昨收: 除权日还原交易所除权参考价, 否则用原始昨收
    _adj_today = pl.col("close") / pl.col("raw_close")
    _adj_yesterday = (
        pl.col("close").shift(1).over("symbol")
        / pl.col("raw_close").shift(1).over("symbol")
    )
    _adj_changed = (
        ((_adj_today - _adj_yesterday).abs() > 1e-6)
        & _adj_today.is_finite()
        & (_adj_today > 0)
    )
    df = df.with_columns(
        pl.when(_adj_changed)
        .then(pl.col("close").shift(1).over("symbol") / _adj_today)
        .otherwise(pl.col("raw_close").shift(1).over("symbol"))
        .alias("_prev_raw_close")
    )
    _prev_ok = pl.col("_prev_raw_close").is_not_null() & (pl.col("_prev_raw_close") > 0)
    df = df.with_columns(
        pl.when(pl.col("_no_price_limit") | ~_prev_ok)
        .then(None)
        .otherwise(limit_price_expr("_prev_raw_close", "_limit_pct", up=True) - 0.005)
        .alias("_limit_up_price"),
        pl.when(pl.col("_no_price_limit") | ~_prev_ok)
        .then(None)
        .otherwise(limit_price_expr("_prev_raw_close", "_limit_pct", up=False) + 0.005)
        .alias("_limit_down_price"),
    )
    # 涨停 / 跌停判定 (指数无涨跌停概念, 直接判否)
    _is_stock = pl.col("kind") != "index"
    df = df.with_columns(
        pl.when(~_is_stock).then(False)
        .when(pl.col("_limit_up_price").is_null()).then(None)
        .when(pl.col("raw_close") > 0)
        .then(pl.col("raw_close") >= pl.col("_limit_up_price"))
        .otherwise(None)
        .cast(pl.Boolean)
        .alias("_is_limit_up"),
        pl.when(~_is_stock).then(False)
        .when(pl.col("_limit_down_price").is_null()).then(None)
        .when(pl.col("raw_close") > 0)
        .then(pl.col("raw_close") <= pl.col("_limit_down_price"))
        .otherwise(None)
        .cast(pl.Boolean)
        .alias("_is_limit_down"),
    )
    df = add_run_length(df, "_is_limit_up", "consecutive_limit_ups")
    df = add_run_length(df, "_is_limit_down", "consecutive_limit_downs")
    # 换手率依赖当时的流通股本, 不可回推 → 置空 (与 TSP 列注释一致)
    df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("turnover_rate"))
    # 收盘时间戳(毫秒): 当日 15:00
    df = df.with_columns(
        (pl.col("date") + pl.duration(hours=CLOSE_HOUR))
        .dt.timestamp("ms")
        .alias("quote_ts")
    )
    return df.drop(
        "_prev_raw_close", "_limit_pct", "_limit_up_price", "_limit_down_price",
        "_is_limit_up", "_is_limit_down", "_is_st",
        "_no_limit_days", "_no_limit_until", "_no_price_limit",
    )


def write_partitions(
    df: pl.DataFrame,
    targets: list[tuple[Path, list[str], object | None]],
    label: str,
    workers: int = 8,
) -> int:
    """按 date 分区写出 (一次分区, 多目标并行落盘)。

    target = (目标目录, 列清单, 变换函数或 None)。

    date 保留为真实列而不是只做路径分区: TSP 读最新分区用的是
    read_parquet(path, glob=False), 它不像 scan_parquet 那样把分区路径还原成列,
    缺 date 会让指标流水线拿不到日期。
    """
    if df.is_empty():
        return 0
    # as_dict=True 返回 {(date,): DataFrame}; include_key=True 把 date 列保留在分区里。
    groups = df.partition_by("date", maintain_order=True, as_dict=True, include_key=True)
    for out_dir, _, _ in targets:
        out_dir.mkdir(parents=True, exist_ok=True)

    def _write(item: tuple[tuple[object, ...], pl.DataFrame]) -> None:
        key, part = item
        date_value = key[0]
        date_str = (
            date_value.strftime("%Y-%m-%d")
            if hasattr(date_value, "strftime")
            else str(date_value)
        )
        for out_dir, columns, transform in targets:
            target_dir = out_dir / f"date={date_str}"
            target_dir.mkdir(parents=True, exist_ok=True)
            data = transform(part) if transform is not None else part
            data.select(columns).write_parquet(
                target_dir / "part.parquet", compression="zstd"
            )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_write, groups.items()))
    log(f"{label}: {len(groups)} 个日期分区 → {', '.join(str(t[0]) for t in targets)}")
    return len(groups)


def to_raw_prices(part: pl.DataFrame) -> pl.DataFrame:
    """enriched (前复权) → 原始日 K (未复权)。

    factor = close / raw_close 即当日复权比例 (等于 1/累积因子)。

    ⚠ open 必须直接用 raw_open, 不能写成 ``open * factor``:
    那样等于把前复权开盘价多除了一次累积因子, 高分红老股 (累积因子 3~10)
    的开盘价会缩小 10~100 倍, 直接破坏 open_t+1 撮合价与整手数。
    2023-06-28 的 600998.SH 就是实例: open=1.545, 正确值 15.03。
    """
    return (
        part.with_columns((pl.col("close") / pl.col("raw_close")).alias("_factor"))
        .with_columns(
            pl.col("raw_open").alias("open"),
            pl.col("raw_close").alias("close"),
            pl.col("raw_high").alias("high"),
            pl.col("raw_low").alias("low"),
        )
        .drop("_factor", "raw_open")
    )


def load_stock_names() -> dict[str, dict[str, object]]:
    """akshare 全市场代码-名称表 → {symbol: {name, exchange, is_st}} (可选, 失败则留空)。"""
    cache = ROOT / "data" / "stock_names.json"
    raw: dict[str, list[str]] = {}
    if cache.exists():
        try:
            raw = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
    if not raw:
        try:
            import akshare as ak

            df = ak.stock_info_a_code_name()
            table: dict[str, list[str]] = {}
            for code, name in df.iter_rows():
                code = str(code).strip().zfill(6)
                if not code.isdigit():
                    continue
                if code.startswith(("600", "601", "603", "605", "688", "689")):
                    exch = "SH"
                elif code.startswith(("43", "83", "87", "88", "920")):
                    exch = "BJ"
                else:
                    exch = "SZ"
                table[code] = [str(name), exch]
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
            log(f"股票名称表: {len(table)} 条 (缓存 {cache})")
            raw = table
        except Exception as exc:
            log(f"股票名称表拉取失败 (不影响行情移植): {exc}")
            raw = {}
    out: dict[str, dict[str, object]] = {}
    for code, value in raw.items():
        name = str(value[0])
        exch = str(value[1])
        out[f"{code}.{exch}"] = {
            "name": name,
            "exchange": exch,
            # ST 标记取当前状态 (历史 ST 变更不可回推, 已知误差)
            "is_st": "ST" in name.upper(),
        }
    return out


def listing_dates(frame: pl.DataFrame) -> dict[str, object]:
    """symbol → 数据集内首个交易日 (近似上市日)。"""
    if frame.is_empty():
        return {}
    agg = frame.group_by("symbol").agg(pl.col("date").min().alias("first"))
    return dict(zip(agg["symbol"].to_list(), agg["first"].to_list(), strict=True))


def load_instruments(
    meta: pl.DataFrame,
    dst: Path,
    kind: str,
    names: dict[str, dict[str, object]],
    listing: dict[str, object],
) -> None:
    """写 instruments / instruments_index。

    列契约: symbol, name, code, exchange, listing_date, float_shares。
    float_shares 不可回推 → 置空 (换手率因此仍为空, 与 enriched 一致)。
    """
    if meta.is_empty():
        return
    table = meta.filter(pl.col("kind") == kind).unique(subset=["symbol"])
    if names:
        table = table.with_columns(
            pl.col("symbol")
            .replace_strict(
                {s: v["name"] for s, v in names.items()},
                default=None,
                return_dtype=pl.Utf8,
            )
            .alias("name")
        )
    else:
        table = table.with_columns(pl.lit(None, dtype=pl.Utf8).alias("name"))
    table = table.with_columns(
        pl.col("symbol").str.split(".").list.last().alias("exchange")
    )
    table = table.with_columns(
        pl.col("symbol")
        .replace_strict(listing, default=None, return_dtype=pl.Date)
        .alias("listing_date")
    )
    table = table.with_columns(pl.lit(None, dtype=pl.Float64).alias("float_shares"))
    out = dst / ("instruments" if kind == "stock" else "instruments_index")
    out.mkdir(parents=True, exist_ok=True)
    table.select(
        "symbol", "name", "code", "exchange", "listing_date", "float_shares"
    ).write_parquet(out / "part.parquet")
    named = table.filter(pl.col("name").is_not_null()).height
    log(f"instruments[{kind}]: {table.height} 条 (有名称 {named} 条) → {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个 CSV (验证用)")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="按 (kind,exchange) 分组各取 N 个 CSV —— 覆盖全部市场的验证取样",
    )
    parser.add_argument("--batch", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8, help="并行写盘线程数")
    args = parser.parse_args()

    src: Path = args.src
    dst: Path = args.dst
    if not src.is_dir():
        raise SystemExit(f"源目录不存在: {src}")

    paths = sorted(p for p in src.glob("*.csv"))
    if args.sample:
        # 按 (kind, exchange) 分桶各取 N 个, 避免 --limit 只命中排序最前的单一市场
        buckets: dict[tuple[str, str], list[Path]] = {}
        for p in paths:
            info = classify(p)
            if info is None:
                continue
            symbol, kind = info
            buckets.setdefault((kind, symbol.split(".")[1]), []).append(p)
        paths = []
        for key in sorted(buckets):
            picked = buckets[key][: args.sample]
            log(f"取样 {key}: {len(picked)} 个")
            paths.extend(picked)
        paths.sort()
    elif args.limit:
        paths = paths[: args.limit]
    log(f"源目录 {src} → {len(paths)} 个 CSV")
    log(f"目标目录 {dst}")

    stock_frames: list[pl.DataFrame] = []
    index_frames: list[pl.DataFrame] = []
    all_meta: list[pl.DataFrame] = []
    started = time.perf_counter()

    for offset in range(0, len(paths), args.batch):
        chunk = paths[offset : offset + args.batch]
        raw, meta = build_frames(chunk)
        if not raw.is_empty():
            for kind, sink in (("stock", stock_frames), ("index", index_frames)):
                part = raw.filter(pl.col("kind") == kind)
                if not part.is_empty():
                    sink.append(part)
        if not meta.is_empty():
            all_meta.append(meta)
        done = min(offset + args.batch, len(paths))
        log(f"读取 {done}/{len(paths)}  ({time.perf_counter() - started:.1f}s)")

    if not all_meta:
        raise SystemExit("没有可识别的 CSV")
    meta = pl.concat(all_meta, how="vertical_relaxed").unique(subset=["symbol"])

    names = load_stock_names()
    is_st_map = {s: bool(v["is_st"]) for s, v in names.items()}
    stock_frame = (
        pl.concat(stock_frames, how="vertical_relaxed") if stock_frames else pl.DataFrame()
    )
    index_frame = (
        pl.concat(index_frames, how="vertical_relaxed") if index_frames else pl.DataFrame()
    )
    enriched_stock = (
        enrich(stock_frame, is_st_map) if not stock_frame.is_empty() else pl.DataFrame()
    )
    enriched_index = (
        enrich(index_frame, is_st_map) if not index_frame.is_empty() else pl.DataFrame()
    )
    log(f"个股 {enriched_stock.height} 行 / 指数 {enriched_index.height} 行")

    enriched_cols = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount",
        "raw_close", "raw_high", "raw_low", "turnover_rate",
        "consecutive_limit_ups", "consecutive_limit_downs", "quote_ts",
    ]
    daily_cols = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount", "quote_ts",
    ]

    for label, frame, enriched_dir, raw_dir in (
        ("个股", enriched_stock, "kline_daily_enriched", "kline_daily"),
        ("指数", enriched_index, "kline_index_enriched", "kline_index_daily"),
    ):
        if frame.is_empty():
            continue
        # 一次分区, 同时落 enriched 与 raw 两个目录
        write_partitions(
            frame,
            [
                (dst / enriched_dir, enriched_cols, None),
                (dst / raw_dir, daily_cols, to_raw_prices),
            ],
            f"{label} 日K",
            workers=args.workers,
        )
    # 上市日 (近似) 需在释放大对象前算出
    stock_listing = listing_dates(stock_frame)
    index_listing = listing_dates(index_frame)
    # 释放大对象, 避免后续 instruments 写入时内存叠加
    del enriched_stock, enriched_index, stock_frame, index_frame, frame

    load_instruments(meta, dst, "stock", names, stock_listing)
    load_instruments(meta, dst, "index", names, index_listing)
    log(f"完成, 用时 {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    sys.exit(main())

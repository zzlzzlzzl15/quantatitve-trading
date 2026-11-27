"""用 akshare 采集 A 股日线行情, 输出 qlib dump_bin 兼容的 CSV.

数据源: 新浪财经 (ak.stock_zh_a_hist_sina)
输出: <out_dir>/<symbol>.csv, 列为 date,open,high,low,close,volume,vwap,factor

字段约定 (与 qlib 回测引擎语义一致):
  - factor  = 前复权因子, 即 原始价 / factor = 前复权价; qlib 回测用
              trade_unit/factor 做整手取整, 故该列不可为 NaN
  - open/high/low/close = 前复权价 (raw / factor), 保证收益率与标签无除权跳空
  - vwap    = 成交额/成交量 后再做同样复权, 与价格同一量纲
  - volume  = 成交量(股), 复权不影响股数, 保持原始值

用法:
    python scripts/fetch_akshare_data.py --out data/akshare_cn_1d --start 20100101
    python scripts/fetch_akshare_data.py --limit 20        # 小样本试采
    python scripts/fetch_akshare_data.py --jobs 4          # 4 进程并发(推荐)
断点续采: 已存在的 CSV 默认跳过, 加 --force 可重新抓取.

并发说明: 必须用多进程而非多线程. 新浪行情接口每次请求都会新建
py_mini_racer (V8 isolate), V8 不支持跨线程并发创建 isolate, 线程池会
触发 libmini_racer CHECK-fail 导致进程 SIGTRAP 崩溃.
"""

import argparse
import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import akshare as ak
import numpy as np
import pandas as pd

# 前缀推断: 沪市 6xx/68x, 深市 0xx/3xx, 北交所 4xx/8xx/920
SH_PREFIXES = ("600", "601", "603", "605", "688", "689")
BJ_PREFIXES = ("43", "83", "87", "88", "920")

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def market_of(code: str) -> str:
    """按 6 位代码判断交易所前缀."""
    code = str(code).strip().zfill(6)
    if code.startswith(SH_PREFIXES):
        return "sh"
    if code.startswith(BJ_PREFIXES):
        return "bj"
    return "sz"


def build_universe(include_delisted: bool = True) -> list:
    """获取 A 股代码池 (含已退市, 避免幸存者偏差)."""
    symbols = set()

    cur = ak.stock_info_a_code_name()
    for code in cur["code"].tolist():
        code = str(code).strip()
        if code.isdigit() and len(code) == 6:
            symbols.add(f"{market_of(code)}{code}")
    log(f"在市股票: {len(symbols)} 只")

    if include_delisted:
        for fn_name in ("stock_info_sh_delist", "stock_info_sz_delist"):
            fn = getattr(ak, fn_name, None)
            if fn is None:
                continue
            try:
                df = fn()
                if df is None or df.empty:
                    continue
                col = "公司代码" if "公司代码" in df.columns else df.columns[0]
                for code in df[col].tolist():
                    code = str(code).strip()
                    if code.isdigit() and len(code) == 6:
                        symbols.add(f"{market_of(code)}{code}")
                log(f"{fn_name}: 累计 {len(symbols)} 只")
            except Exception as e:  # 退市表结构可能变化, 失败不影响主流程
                log(f"{fn_name} 获取失败(忽略): {type(e).__name__}: {e}")

    return sorted(symbols)


def fetch_one(symbol: str, start: str, end: str, retries: int, delay: float):
    """抓取单只股票, 返回 (symbol, DataFrame) 或 (symbol, None)."""
    for attempt in range(1, retries + 1):
        try:
            raw = ak.stock_zh_a_hist_sina(symbol=symbol, start_date=start, end_date=end, adjust="")
            if raw is None or raw.empty:
                return symbol, None
            fac = ak.stock_zh_a_hist_sina(symbol=symbol, start_date=start, end_date=end, adjust="qfq-factor")

            df = raw.copy()
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)

            # 前复权因子是事件级 step function: 取 <= 当日的最近一次事件值
            ev_dates = pd.to_datetime(fac["date"], errors="coerce").astype("datetime64[ns]").to_numpy()
            ev_vals = pd.to_numeric(fac["qfq_factor"], errors="coerce").to_numpy(dtype="float64")
            ok = ~pd.isna(ev_dates)
            ev_dates, ev_vals = ev_dates[ok], ev_vals[ok]
            order = np.argsort(ev_dates)
            ev_dates, ev_vals = ev_dates[order], ev_vals[order]

            day_dates = df["date"].to_numpy(dtype="datetime64[ns]")
            if len(ev_dates):
                idx = np.searchsorted(ev_dates, day_dates, side="right") - 1
                factor = np.where(idx >= 0, ev_vals[np.clip(idx, 0, None)], np.nan)
            else:
                factor = np.ones(len(df))
            factor = pd.Series(factor).ffill().bfill().to_numpy(dtype="float64")
            # 极端情况下仍可能有 NaN, 用 1.0 兜底(qlib 要求 factor 不为 NaN)
            factor = np.where(np.isfinite(factor) & (factor > 0), factor, 1.0)

            out = pd.DataFrame(
                {
                    "date": df["date"].dt.strftime("%Y-%m-%d"),
                    "open": df["open"].to_numpy(dtype="float64") / factor,
                    "high": df["high"].to_numpy(dtype="float64") / factor,
                    "low": df["low"].to_numpy(dtype="float64") / factor,
                    "close": df["close"].to_numpy(dtype="float64") / factor,
                    "volume": df["volume"].to_numpy(dtype="float64"),
                    "vwap": (df["amount"].to_numpy(dtype="float64") / df["volume"].to_numpy(dtype="float64")) / factor,
                    "factor": factor,
                }
            )
            out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close", "factor"])
            # 新浪对停牌/无成交日会返回 0 价, 必须剔除:
            # 0 价会让收益率变成 -100%, 污染标签与因子计算
            valid = (out[["open", "high", "low", "close"]] > 0).all(axis=1) & (out["volume"] > 0)
            out = out[valid].reset_index(drop=True)
            return symbol, out
        except Exception as e:
            if attempt >= retries:
                return symbol, None
            time.sleep(delay * attempt * 2)
    return symbol, None


def _split(items: list, n: int) -> list:
    """把列表切成至多 n 批, 尽量均分."""
    if n <= 1:
        return [items]
    size = (len(items) + n - 1) // n
    return [items[i : i + size] for i in range(0, len(items), size)]


def work_batch(symbols: list, out_dir: str, start: str, end: str, retries: int, delay: float):
    """子进程任务: 串行抓取一批股票并落盘, 返回 [(symbol, ok, rows), ...].

    注意: 必须在进程池内运行. akshare 的新浪行情接口每次请求都会新建
    py_mini_racer (V8 isolate), V8 隔离器不支持跨线程并发创建,
    并发调用会触发 libmini_racer 的 CHECK-fail 直接崩溃. 进程隔离可规避.
    """
    results = []
    for symbol in symbols:
        sym, df = fetch_one(symbol, start, end, retries, delay)
        if df is None or df.empty:
            results.append((sym, False, 0))
            continue
        try:
            df.to_csv(os.path.join(out_dir, f"{sym}.csv"), index=False)
            results.append((sym, True, len(df)))
        except Exception as e:
            log(f"  [写盘失败] {sym}: {type(e).__name__}: {e}")
            results.append((sym, False, 0))
        if delay > 0:
            time.sleep(delay)  # 新浪大量抓取易封 IP, 每次请求后强制间隔
    return results


def main() -> int:
    p = argparse.ArgumentParser(description="采集 A 股日线数据(qlib dump_bin 兼容 CSV)")
    p.add_argument("--out", default="data/akshare_cn_1d", help="输出目录")
    p.add_argument("--start", default="20100101", help="起始日期")
    p.add_argument("--end", default=pd.Timestamp.today().strftime("%Y%m%d"), help="结束日期")
    p.add_argument("--limit", type=int, default=0, help="最多采集多少只, 0=全部")
    p.add_argument("--jobs", type=int, default=4, help="并发进程数(多进程可避开 V8 线程安全问题)")
    p.add_argument("--delay", type=float, default=0.25, help="每次请求后的间隔秒数(防封禁)")
    p.add_argument("--retries", type=int, default=3, help="单只股票失败重试次数")
    p.add_argument("--force", action="store_true", help="已存在的文件也重新抓取")
    p.add_argument("--no-delisted", action="store_true", help="不包含已退市股票")
    args = p.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    log(f"输出目录: {out_dir}")
    log(f"区间: {args.start} ~ {args.end}")

    universe = build_universe(include_delisted=not args.no_delisted)
    if args.limit:
        universe = universe[: args.limit]
    log(f"待采集: {len(universe)} 只")

    todo = [s for s in universe if args.force or not os.path.exists(os.path.join(out_dir, f"{s}.csv"))]
    log(f"其中 {len(todo)} 只需要抓取 (其余已存在, 跳过)")

    ok, fail = 0, 0
    t0 = time.time()

    if args.jobs <= 1:
        batches = [todo]  # 单进程: 串行, 省去 spawn 开销
    else:
        batches = _split(todo, args.jobs * 4)  # 多切几批, 进程间负载更均衡

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as pool:
        futures = [
            pool.submit(work_batch, b, out_dir, args.start, args.end, args.retries, args.delay)
            for b in batches
        ]
        done = 0
        for fut in as_completed(futures):
            for sym, success, n in fut.result():
                done += 1
                if success:
                    ok += 1
                else:
                    fail += 1
                    log(f"  [失败] {sym}")
            el = time.time() - t0
            rate = done / el if el else 0
            eta = (len(todo) - done) / rate if rate else 0
            log(f"  进度 {done}/{len(todo)}  成功 {ok} 失败 {fail}  {rate:.1f} 只/秒  预计剩余 {eta / 60:.1f} 分钟")

    log(f"完成: 成功 {ok}, 失败 {fail}, 耗时 {(time.time() - t0) / 60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    sys.exit(main())

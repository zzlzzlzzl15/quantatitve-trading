"""拉取全市场财务数据 (东财 datacenter-web) 写入 TSP 的 data/financials/。

数据源: 东方财富 datacenter-web (akshare 封装), 四张表按报告期整期拉取:
  metrics       业绩报表   stock_yjbb_em   → 主要指标 (EPS/BPS/ROE/毛利率/同比)
  income        利润表     stock_lrb_em    → 营收/成本/费用/利润
  balance_sheet 资产负债表 stock_zcfz_em    → 资产/负债/权益
  cash_flow     现金流量表 stock_xjll_em    → 经营/投资/筹资现金流

落盘契约 (与 TSP repository.read_parquet_views 对齐):
  data/financials/<table>/part.parquet
  列: symbol (代码.交易所) / period_end (报告期) / announce_date (公告日) / 指标列

设计要点:
  - 并发维度 = 报告期 (每期内部 akshare 自行分页), 线程池 6 路; akshare 只做 IO,
    无共享状态, 线程安全。
  - 分片落盘 (.fin_cache/<table>_<period>.parquet) → 可断点续采, 最后合并。
  - 列名规范: akshare 的 rename 残留空格/换行 (如 '营业总收 入-同比增长'),
    统一去空白后按映射表转 TSP canonical 名。
  - symbol 由 6 位代码映射自 data/instruments/part.parquet (只保留在册标的)。

用法
----
    python 脚本/工具/fetch_financials_to_tsp.py                 # 全量
    python 脚本/工具/fetch_financials_to_tsp.py --periods 2     # 试跑最近 2 期
    python 脚本/工具/fetch_financials_to_tsp.py --workers 8
"""

from __future__ import annotations
import sys

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
DEFAULT_DST = ROOT / "external" / "tick-stock-panel" / "data"
CACHE_DIR = ROOT / "data" / ".fin_cache"

# 报告期起点 (含): 2010Q1
FIRST_PERIOD = "2010-03-31"

# 中文列 (去空白后) → TSP canonical 名。canonical 沿用 TSP 官方 fuyao 插件的命名,
# 使本地源与付费源 (fuyao/tdxquant) 的数据可无缝共存互备。
METRICS_MAP = {
    "每股收益": "eps_basic",
    "营业总收入-营业总收入": "total_operating_income",
    "营业总收入-同比增长": "revenue_yoy",
    "营业总收入-季度环比增长": "revenue_qoq",
    "净利润-净利润": "net_income",
    "净利润-同比增长": "net_income_yoy",
    "净利润-季度环比增长": "net_income_qoq",
    "每股净资产": "bps",
    "净资产收益率": "roe",
    "每股经营现金流量": "operating_cash_flow_per_share",
    "销售毛利率": "gross_margin",
    "所处行业": "industry",
}

INCOME_MAP = {
    "营业总收入": "revenue",
    "营业总收入同比": "revenue_yoy",
    "营业总支出-营业支出": "operating_cost",
    "营业总支出-销售费用": "selling_expense",
    "营业总支出-管理费用": "admin_expense",
    "营业总支出-财务费用": "financial_expense",
    "营业总支出-营业总支出": "total_operating_cost",
    "营业利润": "operating_profit",
    "利润总额": "total_profit",
    "净利润": "net_income",
    "净利润同比": "net_income_yoy",
}

BALANCE_MAP = {
    "资产-货币资金": "cash_and_equivalents",
    "资产-应收账款": "accounts_receivable",
    "资产-存货": "inventory",
    "资产-总资产": "total_assets",
    "资产-总资产同比": "total_assets_yoy",
    "负债-应付账款": "accounts_payable",
    "负债-预收账款": "advance_receipts",
    "负债-总负债": "total_liabilities",
    "负债-总负债同比": "total_liabilities_yoy",
    "资产负债率": "debt_to_asset_ratio",
    "股东权益合计": "total_equity",
}

CASHFLOW_MAP = {
    "净现金流-净现金流": "net_cash_change",
    "净现金流-同比增长": "net_cash_yoy",
    "经营性现金流-现金流量净额": "net_operating_cash_flow",
    "经营性现金流-净现金流占比": "operating_cash_to_revenue",
    "投资性现金流-现金流量净额": "net_investing_cash_flow",
    "投资性现金流-净现金流占比": "investing_cash_to_revenue",
    "融资性现金流-现金流量净额": "net_financing_cash_flow",
    "融资性现金流-净现金流占比": "financing_cash_to_revenue",
}

TABLES = {
    "metrics": ("stock_yjbb_em", METRICS_MAP),
    "income": ("stock_lrb_em", INCOME_MAP),
    "balance_sheet": ("stock_zcfz_em", BALANCE_MAP),
    "cash_flow": ("stock_xjll_em", CASHFLOW_MAP),
}

DATE_COL = {
    "metrics": "最新公告日期",
    "income": "公告日期",
    "balance_sheet": "公告日期",
    "cash_flow": "公告日期",
}


def log(msg: str) -> None:
    print(f"[fin] {msg}", flush=True)


def norm_col(name: str) -> str:
    """去掉 akshare rename 残留的空格/换行 (含全角空格)。"""
    return re.sub(r"[\s\u3000]+", "", str(name))


def silence_tqdm() -> None:
    """akshare 分页用 tqdm, 多线程下输出会互相穿插 → 换成空实现。"""
    class _Silent:
        def __call__(self, iterable, *a, **k):
            return iterable

        def __getattr__(self, _name):
            return lambda *a, **k: self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    try:
        import akshare.utils.tqdm as tq

        tq.get_tqdm = lambda *a, **k: _Silent()
    except Exception:  # noqa: BLE001 - tqdm 静音失败不影响主流程
        pass


def quarter_periods(start: str) -> list[str]:
    """从 start (YYYY-MM-DD) 起枚举季度末报告期, 直到今天 (只含已披露期)。"""
    sy, sm, _ = (int(x) for x in start.split("-"))
    year, q = sy, (sm - 1) // 3 + 1
    out: list[str] = []
    today = date.today()
    while True:
        month, day = q * 3, 31
        if month == 6:
            day = 30
        elif month == 9:
            day = 30
        elif month == 12:
            day = 31
        period = date(year, month, day)
        # 报告期需已过披露窗口(次月), 否则跳过
        if period > today:
            break
        out.append(period.isoformat())
        q += 1
        if q > 4:
            q = 1
            year += 1
    return out


def load_symbol_map(dst: Path) -> dict[str, str]:
    """6 位代码 → TSP symbol (仅在册标的)。"""
    inst = pd.read_parquet(dst / "instruments" / "part.parquet", columns=["code", "symbol"])
    pairs = inst.drop_duplicates(subset=["code"])
    return dict(zip(pairs["code"].astype(str).str.zfill(6), pairs["symbol"], strict=True))


def fetch_period(table: str, period: str) -> pd.DataFrame | None:
    """拉单期单表, 返回规范化的 pandas 帧。"""
    import akshare as ak

    fn_name, col_map = TABLES[table]
    fn = getattr(ak, fn_name)
    df = fn(date=period.replace("-", ""))
    if df is None or df.empty:
        return None

    df = df.rename(columns={c: norm_col(c) for c in df.columns})
    ann_src = norm_col(DATE_COL[table])
    keep = {"股票代码": "code"}
    if ann_src in df.columns:
        keep[ann_src] = "announce_date"
    for src, dst_name in col_map.items():
        if src in df.columns:
            keep[src] = dst_name
    if "股票代码" not in keep:
        return None
    df = df[list(keep.keys())].rename(columns=keep)

    # 报告期 / 公告日
    df["period_end"] = period
    if "announce_date" in df.columns:
        df["announce_date"] = pd.to_datetime(df["announce_date"], errors="coerce")
    else:
        df["announce_date"] = pd.NaT

    # 数值列统一 Float64 (行业列保持字符串, 日期列不参与数值化)
    for c in df.columns:
        if c in ("code", "industry", "period_end", "announce_date"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df


def fetch_one(table: str, period: str) -> tuple[str, str, pd.DataFrame | None, str]:
    """线程池任务: 优先命中缓存, 否则抓取并写分片。"""
    cache = CACHE_DIR / f"{table}_{period}.parquet"
    if cache.exists():
        try:
            return table, period, pd.read_parquet(cache), "cache"
        except Exception:  # noqa: BLE001 - 缓存损坏则重抓
            cache.unlink(missing_ok=True)
    try:
        df = fetch_period(table, period)
    except Exception as exc:  # noqa: BLE001 - 单期失败不影响整体
        return table, period, None, f"error: {exc}"
    if df is None or df.empty:
        return table, period, None, "empty"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return table, period, df, "ok"


def merge_table(dst: Path, table: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    """合并全期 → 规范列序 → 写 TSP 目录。"""
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    merged["code"] = merged["code"].astype(str).str.zfill(6)
    sym_map = load_symbol_map(dst)
    merged["symbol"] = merged["code"].map(sym_map)
    merged = merged[merged["symbol"].notna()].drop(columns=["code"])

    # 列序: symbol / period_end / announce_date / 其余
    head = ["symbol", "period_end", "announce_date"]
    rest = [c for c in merged.columns if c not in head]
    merged = merged[[c for c in head if c in merged.columns] + rest]

    merged["period_end"] = pd.to_datetime(merged["period_end"], errors="coerce").dt.date
    if "announce_date" in merged.columns:
        merged["announce_date"] = pd.to_datetime(merged["announce_date"], errors="coerce").dt.date

    merged = merged.drop_duplicates(subset=["symbol", "period_end"], keep="last")
    merged = merged.sort_values(["symbol", "period_end"]).reset_index(drop=True)

    out_dir = dst / "financials" / table
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_dir / "part.parquet", index=False, engine="pyarrow")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="拉取全市场财务数据写入 TSP")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--periods", type=int, default=0, help="只取最近 N 期 (0=全部)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tables", default=",".join(TABLES), help="逗号分隔的表名")
    args = parser.parse_args()

    silence_tqdm()
    tables = [t.strip() for t in args.tables.split(",") if t.strip()]

    periods = quarter_periods(FIRST_PERIOD)
    if args.periods:
        periods = periods[-args.periods :]
    log(f"报告期 {periods[0]} ~ {periods[-1]} (共 {len(periods)} 期), 表 {tables}")

    tasks = [(t, p) for t in tables for p in periods]
    t0 = time.time()
    collected: dict[str, list[pd.DataFrame]] = {t: [] for t in tables}
    stats: dict[str, int] = {"ok": 0, "cache": 0, "empty": 0, "error": 0}
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, t, p): (t, p) for t, p in tasks}
        done = 0
        for fut in as_completed(futures):
            table, period, df, status = fut.result()
            stats[status.split(":")[0]] = stats.get(status.split(":")[0], 0) + 1
            if status.startswith("error"):
                errors.append(f"{table}@{period}: {status}")
            if df is not None:
                collected[table].append(df)
            done += 1
            if done % 20 == 0 or done == len(tasks):
                el = time.time() - t0
                rate = done / el if el else 0
                log(
                    f"进度 {done}/{len(tasks)} ({el:.0f}s, {rate:.2f} 期/s) "
                    f"ok={stats['ok']} cache={stats['cache']} empty={stats['empty']} err={stats['error']}"
                )

    for table in tables:
        merged = merge_table(args.dst, table, collected[table])
        if merged.empty:
            log(f"!! {table}: 无数据")
            continue
        cols = list(merged.columns)
        log(
            f"{table}: {len(merged)} 行 / {merged['symbol'].nunique()} 只标的 / "
            f"{merged['period_end'].nunique()} 个报告期 / {len(cols)} 列 → "
            f"data/financials/{table}/part.parquet"
        )
        log(f"  列: {cols}")

    if errors:
        log(f"失败 {len(errors)} 项, 前 10 条:")
        for e in errors[:10]:
            log(f"  {e}")
    log(f"总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

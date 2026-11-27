"""清洗已采集的 CSV: 剔除停牌脏行与非交易日行.

两类脏数据:
1. 0 价格 / 0 成交量: 新浪行情接口对停牌、无成交日会返回 0. 这些行若进入
   qlib 数据集, 会让日收益率变成 -100%, 污染标签(LABEL0/Ref)和各类价格因子.
2. 非交易日行: 上游偶发把 K 线日期落到周末/节假日(实测 2021-06-27 周日,
   影响 7 只股票). 这些行会被 dump_bin 并进全局交易日历, 使所有标的在该日
   变 NaN, 连带把基准指数序列打断, 回测最大回撤被明显夸大. 必须剔除.

只重写含有脏行的文件, 其余文件保持不动(避免无谓的 IO).

用法:
    python scripts/clean_csv.py --dir data/akshare_cn_1d
"""

import argparse
import glob
import os
import sys

import pandas as pd

_TRADE_DAYS = None


def trade_days() -> set:
    """A 股交易日历(全局缓存)."""
    global _TRADE_DAYS
    if _TRADE_DAYS is None:
        import akshare as ak

        cal = ak.calendar_trade_date_hist_sina()
        col = "trade_date" if "trade_date" in cal.columns else cal.columns[0]
        _TRADE_DAYS = set(pd.to_datetime(cal[col]).dt.strftime("%Y-%m-%d"))
    return _TRADE_DAYS


def clean_one(path: str, dry_run: bool = False, days: set | None = None):
    """返回 (是否被修改, 删除行数, 原始行数, 剩余行数)."""
    df = pd.read_csv(path)
    n0 = len(df)
    if n0 == 0:
        return False, 0, 0, 0

    price_cols = ["open", "high", "low", "close"]
    mask = (df[price_cols] > 0).all(axis=1) & (df["volume"] > 0)
    if days is not None:
        mask &= df["date"].isin(days)
    removed = int((~mask).sum())
    if removed == 0:
        return False, 0, n0, n0

    if not dry_run:
        df[mask].to_csv(path, index=False)
    return True, removed, n0, int(mask.sum())


def main() -> int:
    p = argparse.ArgumentParser(description="清洗采集数据中的脏行")
    p.add_argument("--dir", default="data/akshare_cn_1d", help="CSV 目录")
    p.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    p.add_argument("--no-calendar", action="store_true", help="跳过交易日历校验")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.csv")))
    if not files:
        print(f"目录下没有 CSV: {args.dir}")
        return 1

    days = None
    if not args.no_calendar:
        try:
            days = trade_days()
            print(f"交易日历加载完成: {len(days)} 天")
        except Exception as e:
            print(f"交易日历加载失败(跳过该校验): {type(e).__name__}: {e}")

    modified = 0
    total_removed = 0
    total_rows = 0
    total_kept = 0
    for f in files:
        changed, removed, n0, kept = clean_one(f, args.dry_run, days)
        total_rows += n0
        total_kept += kept
        total_removed += removed
        if changed:
            modified += 1

    mode = "[试运行]" if args.dry_run else ""
    print(f"{mode}扫描文件数 : {len(files)}")
    print(f"{mode}含脏行文件 : {modified}")
    print(f"{mode}总行数     : {total_rows}")
    print(f"{mode}删除行数   : {total_removed} ({total_removed / max(total_rows, 1):.4%})")
    print(f"{mode}保留行数   : {total_kept}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""补采上期所(SHFE)历史分合约日线, 填补 2010-2018 的合约级数据缺口.

为什么需要:
  新浪的分合约接口(futures_zh_daily_sina)最早只能回溯到约 2019-10
  (RB1901 无数据, RB2001 才有), 而用户要求 2010 年至今. 上期所官网的每日
  行情文件(futures_daily_shfe)可回溯到 2010 年且实测 2010-2018 各抽样日期
  100% 成功, 每次请求返回该日全部合约的开高低收/成交量/持仓量/结算价,
  正好是构建无跳空连续合约与展期收益率所需.

  局限: 只有上期所. 郑商所 czce 在 2010-2012 早期返回 BadZipFile(压缩包
  格式变更), 大商所 dce 被反爬拦截(412), 能源中心/中金所早期无数据.
  因此 2010-2018 只能为沪市品种补齐合约级数据, 其余品种该期间仍只能
  用新浪主力连续(含换月跳变), 需在信号层降权或剔除.

用法:
    python 脚本/工具/fetch_shfe_history.py --start 20100101 --end 20181231
"""

from pathlib import Path
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
OUT_DIR = os.path.join(PROJECT, "data", "futures_cn_1d", "contract")


def log(msg: str) -> None:
    print(msg, flush=True)


def trading_days(start: str, end: str) -> list[str]:
    """交易日历: 用 A 股日历近似(上期所与 A 股交易日基本一致).

    上期所有周末及法定节假日休市, 与 A 股日历重合度高. 少数差异(如
    交易所特定假市)由接口返回空/失败自行处理.
    """
    import akshare as ak

    cal = ak.calendar_trade_date_hist_sina()
    col = "trade_date" if "trade_date" in cal.columns else cal.columns[0]
    d = pd.to_datetime(cal[col])
    d = d[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]
    return [x.strftime("%Y%m%d") for x in d]


def fetch_day(date: str):
    """抓单个交易日的上期所全合约行情."""
    import akshare as ak

    try:
        df = ak.futures_daily_shfe(date=date)
    except Exception:
        return date, None
    if df is None or df.empty:
        return date, None
    if "symbol" not in df.columns or "variety" not in df.columns:
        return date, None
    df = df.copy().reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    # 上期所的 symbol 是 3 位年份老代码(如 CU1507), 与新浪的 4 位 YYMM
    # 解析规则兼容: 只取末 4 位即可还原年份月份.
    df["contract"] = df["symbol"].astype(str).str.strip().str.upper()
    df["stem"] = df["variety"].astype(str).str.strip().str.upper()
    # 持仓量列名在不同 akshare 版本里是 open_interest 或 hold
    if "open_interest" in df.columns:
        df["hold"] = df["open_interest"]
    elif "hold" in df.columns:
        df["hold"] = df["hold"]
    else:
        return date, None
    cols = ["date", "contract", "stem", "open", "high", "low", "close",
            "volume", "hold", "settle"]
    for c in ["open", "high", "low", "close", "volume", "hold", "settle"]:
        if c not in df.columns:
            df[c] = np.nan
    df = df[cols]
    for c in ["open", "high", "low", "close", "volume", "hold", "settle"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    # 只保留标准合约代码: 品种字母 + 4 位数字
    df = df[df["contract"].str.match(r"^[A-Z]{1,3}\d{4}$")]
    return date, df


def main() -> int:
    p = argparse.ArgumentParser(description="补采上期所历史分合约日线")
    p.add_argument("--start", default="20100101")
    p.add_argument("--end", default="20181231")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default=OUT_DIR)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    days = trading_days(args.start, args.end)
    log(f"上期所历史补采: {len(days)} 个交易日 ({args.start} ~ {args.end})")

    t0 = time.time()
    frames = []
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(fetch_day, d): d for d in days}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                date, df = fut.result()
            except Exception as e:
                # 单个交易日的接口异常不应中断整个采集
                fail += 1
                df = None
                if i <= 3:
                    log(f"  [{fut}] 异常: {type(e).__name__}: {str(e)[:100]}")
            if df is None or df.empty:
                fail += 1
            else:
                ok += 1
                frames.append(df)
            if i % 300 == 0:
                log(f"  进度 {i}/{len(days)}, 成功 {ok}, 失败 {fail}, "
                    f"耗时 {time.time() - t0:.0f}s")

    if not frames:
        log("未取到任何数据")
        return 1

    new = pd.concat(frames, ignore_index=True)
    log(f"新取 {len(new)} 行, {new['contract'].nunique()} 个合约, "
        f"{new['stem'].nunique()} 个品种")

    # 与已有分合约数据合并(按 date+contract 去重, 新数据优先)
    stems = sorted(new["stem"].unique())
    merged_stems = 0
    for st in stems:
        path = os.path.join(args.out, f"{st}.csv")
        add = new[new["stem"] == st]
        if os.path.exists(path):
            old = pd.read_csv(path, parse_dates=["date"])
            old["contract"] = old["contract"].astype(str).str.upper()
            add["contract"] = add["contract"].astype(str).str.upper()
            comb = pd.concat([old, add], ignore_index=True)
            comb = comb.drop_duplicates(subset=["date", "contract"], keep="last")
        else:
            comb = add
        comb = comb.sort_values(["date", "contract"]).reset_index(drop=True)
        comb.to_csv(path, index=False, encoding="utf-8-sig")
        merged_stems += 1

    log(f"合并 {merged_stems} 个品种 -> {args.out}")
    log(f"完成, 耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

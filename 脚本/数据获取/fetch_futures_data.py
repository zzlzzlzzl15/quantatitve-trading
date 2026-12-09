#!/usr/bin/env python3
"""采集国内期货日线数据, 供趋势/偏度/基差三族策略使用.

三个子命令对应三类数据, 采集成本差异很大, 故分开:

  main       主力连续日线 (新浪 RB0/CU0/...)
             覆盖 2010 至今, 84 个品种, 一次请求一个品种(约 0.3s), 全量约 30s.
             注意: 新浪主力连续在换月处存在拼接跳空(实测 RB0 在 2015-06-23
             切到了几乎无成交的合约, 产生 -9.6%/+10.4% 假跳变), 因此该序列
             只能作为"行情参考", 不能直接用于回测. 回测请用 continuous 子命令
             自建的无跳空连续合约.

  contract   分合约日线 (新浪 RB2501/CU2501/...)
             合约代码规则统一为 品种大写 + YYMM (4 位年份), 跨 shfe/dce/czce/
             ine/gfex/cffex 一致, 已逐一实测. 最早可回溯到约 2019-10
             (RB1901 无数据, RB2001 有), 之后每个品种覆盖全部在市合约.
             这是构建无跳空连续合约与展期收益率的唯一可靠来源.

  spot       现货价与基差 (新浪现货报价)
             字段含 spot_price / near_contract_price / dominant_contract_price /
             near_basis_rate / dom_basis_rate, 是基差族(现货-期货基差)的直接输入.
             覆盖 2014 年起(2012 年及以前该接口返回空), 逐日循环抓取, 较慢.

并发说明: 新浪期货行情接口走 requests, 不涉及 py_mini_racer(V8 isolate),
不像 A 股的新浪行情接口那样有跨线程崩溃风险, 故用线程池即可.
接口本身按品种/合约粒度, 单次请求约 0.15~0.4s.

用法:
    python 脚本/工具/fetch_futures_data.py main
    python 脚本/工具/fetch_futures_data.py contract --symbols RB,CU,M
    python 脚本/工具/fetch_futures_data.py spot --start 20140101 --end 20251124
"""

from pathlib import Path
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
DATA_DIR = os.path.join(PROJECT, "data", "futures_cn_1d")

# 品种清单: 新浪连续合约代码 -> (中文名, 交易所)
# 来源 ak.futures_display_main_sina(), 已与 QuantMind CN_MAIN 对齐
# (QuantMind 额外含 TL0/T0 两个国债品种, 新浪无对应连续合约, 故不收录).
CN_MAIN = {
    # 大商所 dce
    "V0": ("PVC", "dce"), "P0": ("棕榈油", "dce"), "B0": ("豆二", "dce"),
    "M0": ("豆粕", "dce"), "I0": ("铁矿石", "dce"), "JD0": ("鸡蛋", "dce"),
    "L0": ("塑料", "dce"), "PP0": ("聚丙烯", "dce"), "FB0": ("纤维板", "dce"),
    "BB0": ("胶合板", "dce"), "Y0": ("豆油", "dce"), "C0": ("玉米", "dce"),
    "A0": ("豆一", "dce"), "J0": ("焦炭", "dce"), "JM0": ("焦煤", "dce"),
    "CS0": ("淀粉", "dce"), "EG0": ("乙二醇", "dce"), "RR0": ("粳米", "dce"),
    "EB0": ("苯乙烯", "dce"), "PG0": ("液化石油气", "dce"), "LH0": ("生猪", "dce"),
    "LG0": ("原木", "dce"), "BZ0": ("纯苯", "dce"),
    # 郑商所 czce
    "TA0": ("PTA", "czce"), "OI0": ("菜油", "czce"), "RS0": ("菜籽", "czce"),
    "RM0": ("菜粕", "czce"), "WH0": ("强麦", "czce"), "JR0": ("粳稻", "czce"),
    "SR0": ("白糖", "czce"), "CF0": ("棉花", "czce"), "RI0": ("早籼稻", "czce"),
    "MA0": ("甲醇", "czce"), "FG0": ("玻璃", "czce"), "LR0": ("晚籼稻", "czce"),
    "SF0": ("硅铁", "czce"), "SM0": ("锰硅", "czce"), "CY0": ("棉纱", "czce"),
    "AP0": ("苹果", "czce"), "CJ0": ("红枣", "czce"), "UR0": ("尿素", "czce"),
    "SA0": ("纯碱", "czce"), "PF0": ("短纤", "czce"), "PK0": ("花生", "czce"),
    "SH0": ("烧碱", "czce"), "PX0": ("对二甲苯", "czce"), "PR0": ("瓶片", "czce"),
    "PL0": ("丙烯", "czce"), "SO0": ("葵花籽油", "czce"),
    # 上期所 shfe / 能源中心 ine
    "FU0": ("燃料油", "shfe"), "SC0": ("上海原油", "ine"), "AL0": ("沪铝", "shfe"),
    "RU0": ("天然橡胶", "shfe"), "ZN0": ("沪锌", "shfe"), "CU0": ("沪铜", "shfe"),
    "AU0": ("沪金", "shfe"), "RB0": ("螺纹钢", "shfe"), "PB0": ("沪铅", "shfe"),
    "AG0": ("沪银", "shfe"), "BU0": ("沥青", "shfe"), "HC0": ("热轧卷板", "shfe"),
    "SN0": ("沪锡", "shfe"), "NI0": ("沪镍", "shfe"), "SP0": ("纸浆", "shfe"),
    "NR0": ("20号胶", "ine"), "SS0": ("不锈钢", "shfe"), "LU0": ("低硫燃料油", "ine"),
    "BC0": ("国际铜", "ine"), "AO0": ("氧化铝", "shfe"), "BR0": ("丁二烯橡胶", "shfe"),
    "EC0": ("集运指数欧线", "ine"), "AD0": ("铸造铝合金", "shfe"),
    "OP0": ("胶版印刷纸", "shfe"),
    # 中金所 cffex
    "IF0": ("沪深300指数", "cffex"), "IH0": ("上证50指数", "cffex"),
    "IC0": ("中证500指数", "cffex"), "IM0": ("中证1000指数", "cffex"),
    "TF0": ("5年期国债", "cffex"), "TS0": ("2年期国债", "cffex"),
    # 广期所 gfex
    "SI0": ("工业硅", "gfex"), "LC0": ("碳酸锂", "gfex"), "PS0": ("多晶硅", "gfex"),
    "PT0": ("铂", "gfex"), "PD0": ("钯", "gfex"),
}

# 连续合约代码去掉尾部 0 即合约前缀 (RB0 -> RB)
STEM_OF = {code: code[:-1] for code in CN_MAIN}

# 各交易所的合约月份分布不同, 枚举时用"该品种可能挂牌的月份"做全量尝试,
# 接口对不存在的合约抛 KeyError, 直接跳过即可.
CONTRACT_MONTHS = list(range(1, 13))


def log(msg: str) -> None:
    print(msg, flush=True)


def _akshare():
    import akshare as ak

    return ak


def fetch_one_sina(symbol: str) -> pd.DataFrame | None:
    """抓单个新浪行情序列(连续或分合约), 统一成标准列."""
    ak = _akshare()
    try:
        df = ak.futures_zh_daily_sina(symbol=symbol)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    out = df.rename(columns={"date": "date"}).copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)
    return out


def _write_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


# ---------------- main: 主力连续 ----------------


def cmd_main(args) -> int:
    ak = _akshare()
    out_dir = os.path.join(DATA_DIR, "main")
    os.makedirs(out_dir, exist_ok=True)

    symbols = list(CN_MAIN.keys())
    if args.symbols:
        want = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        symbols = [s for s in symbols if s in want or s[:-1] in want]
    log(f"主力连续采集: {len(symbols)} 个品种 -> {out_dir}")

    t0 = time.time()
    ok = fail = skip = 0
    rows_meta = []

    def job(code: str):
        return code, fetch_one_sina(code)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(job, c): c for c in symbols}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                _, df = fut.result()
            except Exception as e:
                log(f"  [异常] {code}: {type(e).__name__}: {e}")
                fail += 1
                continue
            if df is None or df.empty:
                fail += 1
                continue
            path = os.path.join(out_dir, f"{code}.csv")
            if os.path.exists(path) and not args.force:
                skip += 1
                continue
            name, exch = CN_MAIN[code]
            df = df.assign(symbol=code, stem=STEM_OF[code], name=name, exchange=exch)
            df = df[["date", "symbol", "stem", "name", "exchange", "open", "high",
                     "low", "close", "volume", "hold", "settle"]]
            _write_csv(df, path)
            ok += 1
            rows_meta.append((code, name, exch, len(df), str(df["date"].iloc[0])[:10]))

    log(f"完成: 成功 {ok}, 跳过 {skip}, 失败 {fail}, 耗时 {time.time() - t0:.1f}s")
    if rows_meta:
        m = pd.DataFrame(rows_meta, columns=["symbol", "name", "exchange", "rows", "start"])
        m = m.sort_values("rows", ascending=False)
        log(m.head(15).to_string(index=False))
    return 0


# ---------------- contract: 分合约 ----------------


def _contract_codes(stem: str, start_year: int, end_year: int) -> list[str]:
    """生成某品种在给定年份区间内可能存在的所有合约代码."""
    codes = []
    for y in range(start_year, end_year + 1):
        for m in CONTRACT_MONTHS:
            codes.append(f"{stem}{y % 100:02d}{m:02d}")
    return codes


def cmd_contract(args) -> int:
    out_dir = os.path.join(DATA_DIR, "contract")
    os.makedirs(out_dir, exist_ok=True)

    stems = sorted(set(STEM_OF.values()))
    if args.symbols:
        want = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        stems = [s for s in stems if s in want]

    end_year = int(args.end[:4])
    start_year = int(args.start[:4])
    # 合约代码里的 YY 用 2 位年份表示, 2009 与 2009 之后共用一套枚举
    all_codes: list[tuple[str, str]] = []
    for st in stems:
        for c in _contract_codes(st, start_year, end_year):
            all_codes.append((st, c))
    log(f"分合约采集: {len(stems)} 个品种 x {end_year - start_year + 1} 年 "
        f"= {len(all_codes)} 个候选合约 -> {out_dir}")

    t0 = time.time()
    ok = fail = 0
    per_stem: dict[str, list[pd.DataFrame]] = {st: [] for st in stems}

    def job(pair):
        st, code = pair
        df = fetch_one_sina(code)
        if df is None or df.empty:
            return st, code, None
        return st, code, df

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(job, p): p for p in all_codes}
        done = 0
        for fut in as_completed(futs):
            done += 1
            st, code = futs[fut]
            try:
                _, _, df = fut.result()
            except Exception:
                df = None
            if df is None or df.empty:
                fail += 1
            else:
                ok += 1
                df = df.assign(contract=code, stem=st)
                per_stem[st].append(df)
            if done % 500 == 0:
                log(f"  进度 {done}/{len(all_codes)}, 命中 {ok}, 耗时 {time.time() - t0:.0f}s")

    # 每个品种合并为一个长表 CSV: date, contract, stem, ohlc, volume, hold, settle
    for st, frames in per_stem.items():
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values(["date", "contract"]).reset_index(drop=True)
        df = df[["date", "contract", "stem", "open", "high", "low", "close",
                 "volume", "hold", "settle"]]
        _write_csv(df, os.path.join(out_dir, f"{st}.csv"))
    log(f"完成: 命中 {ok} 个合约, 未命中 {fail}, 品种 {len(stems)}, "
        f"耗时 {time.time() - t0:.1f}s")
    return 0


# ---------------- spot: 现货与基差 ----------------


def cmd_spot(args) -> int:
    ak = _akshare()
    out_dir = os.path.join(DATA_DIR, "spot")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, "spot_basis.csv")
    log(f"现货基差采集: {args.start} ~ {args.end}")

    # akshare 的 futures_spot_price_daily 内部逐日循环, 遇到某个日期返回 False
    # 会直接 return, 导致长区间静默中断(实测 2014-2025 全区间抓到一半就退出).
    # 故改为按月分段抓取, 每段独立请求, 单段失败不影响其他段.
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    months = pd.date_range(start, end, freq="MS")
    frames = []
    t0 = time.time()
    for i, m in enumerate(months, 1):
        m_end = min(m + pd.offsets.MonthEnd(0), end)
        ds, de = m.strftime("%Y%m%d"), m_end.strftime("%Y%m%d")
        try:
            df = ak.futures_spot_price_daily(start_date=ds, end_date=de, symbols="")
        except Exception as e:
            log(f"  [{ds}] 失败: {type(e).__name__}: {str(e)[:80]}")
            continue
        if df is not None and not df.empty:
            frames.append(df)
        if i % 12 == 0 or i == len(months):
            got = sum(len(f) for f in frames)
            log(f"  进度 {i}/{len(months)} 月, 累计 {got} 行, 耗时 {time.time() - t0:.0f}s")

    if not frames:
        log("未取到任何现货数据")
        return 1

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    # --merge: 与已有文件合并(增量补采), 否则覆盖
    if getattr(args, "merge", False) and os.path.exists(out_path):
        old = pd.read_csv(out_path, parse_dates=["date"])
        old["date"] = pd.to_datetime(old["date"])
        df = pd.concat([old, df], ignore_index=True)
        log(f"  与已有文件合并: 原有 {len(old)} 行")
    df = df.sort_values(["symbol", "date"]).drop_duplicates(
        subset=["symbol", "date"], keep="last"
    ).reset_index(drop=True)
    cols = ["date", "symbol", "spot_price", "near_contract", "near_contract_price",
            "dominant_contract", "dominant_contract_price", "near_basis",
            "dom_basis", "near_basis_rate", "dom_basis_rate"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols]
    _write_csv(df, out_path)
    log(f"完成: {len(df)} 行, {df['symbol'].nunique()} 个品种, "
        f"区间 {df['date'].min()} ~ {df['date'].max()}, 耗时 {time.time() - t0:.1f}s")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="采集国内期货日线数据")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("main", help="主力连续日线")
    pm.add_argument("--symbols", default="", help="只抓指定品种, 逗号分隔")
    pm.add_argument("--jobs", type=int, default=8, help="并发线程数")
    pm.add_argument("--force", action="store_true", help="已存在的文件也重新抓取")
    pm.set_defaults(func=cmd_main)

    pc = sub.add_parser("contract", help="分合约日线")
    pc.add_argument("--symbols", default="", help="只抓指定品种(合约前缀), 逗号分隔")
    pc.add_argument("--start", default="20190101", help="起始年份(合约 YY 枚举)")
    pc.add_argument("--end", default="20251231", help="结束年份")
    pc.add_argument("--jobs", type=int, default=8, help="并发线程数")
    pc.set_defaults(func=cmd_contract)

    ps = sub.add_parser("spot", help="现货价与基差")
    ps.add_argument("--start", default="20140101", help="起始日期 YYYYMMDD")
    ps.add_argument("--end", default=pd.Timestamp.today().strftime("%Y%m%d"), help="结束日期")
    ps.add_argument("--force", action="store_true", help="已存在也重抓")
    ps.add_argument("--merge", action="store_true", help="与已有文件合并(增量补采)")
    ps.set_defaults(func=cmd_spot)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

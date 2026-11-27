"""为本地数据集生成 qlib 股票池文件(instruments/csi300.txt 等).

qlib 的 benchmark workflow 用 `market: csi300` 指定股票池, 数据集里必须有
对应的 instruments/csi300.txt (格式: SYMBOL\\tSTART\\tEND). dump_bin 只会
生成 all.txt, 因此这里用 akshare 拉取指数成分股, 再从 all.txt 里查出每只
股票在本地数据集里的真实起止日期(已退市的股票会保留其存续区间).

注意: 成分股是当前快照, 回测中存在幸存者偏差. 该文件用于横向对比不同模型
在同一股票池下的表现, 绝对业绩请以此为参考而非实盘预期.

用法:
    python scripts/build_instrument_pool.py --qlib-dir ~/.qlib/qlib_data/cn_data_akshare
"""

import argparse
import os
import sys

import akshare as ak

# 前缀推断: 沪市 6xx/68x, 深市 0xx/3xx, 北交所 4xx/8xx/920
SH_PREFIXES = ("600", "601", "603", "605", "688", "689")
BJ_PREFIXES = ("43", "83", "87", "88", "920")

# 指数代码 -> (qlib market 名, akshare 指数代码)
POOLS = {
    "csi300": ("000300", "沪深300"),
    "csi500": ("000905", "中证500"),
    "csi100": ("000852", "中证100"),
}


def market_of(code: str) -> str:
    """按 6 位代码判断交易所前缀."""
    code = str(code).strip().zfill(6)
    if code.startswith(SH_PREFIXES):
        return "SH"
    if code.startswith(BJ_PREFIXES):
        return "BJ"
    return "SZ"


def load_all_instruments(qlib_dir: str) -> dict:
    """从 all.txt 读出 {symbol: (start, end)}."""
    path = os.path.join(qlib_dir, "instruments", "all.txt")
    table = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                table[parts[0]] = (parts[1], parts[2])
    return table


def fetch_cons(index_code: str) -> list:
    """取指数当前成分股代码(带市场前缀)."""
    df = ak.index_stock_cons_csindex(symbol=index_code)
    # 列名形如 "成分券代码"; 用去空白的包含匹配避免上游改名/空格差异
    col = next(
        (c for c in df.columns if "成分券" in c and "代码" in c and "英文" not in c),
        None,
    )
    if col is None:
        raise KeyError(f"未找到成分券代码列, 实际列: {list(df.columns)}")
    out = []
    for code in df[col].tolist():
        code = str(code).strip().zfill(6)
        if code.isdigit():
            out.append(f"{market_of(code)}{code}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 qlib 股票池文件")
    ap.add_argument("--qlib-dir", default="~/.qlib/qlib_data/cn_data_akshare")
    ap.add_argument("--pools", default="csi300,csi500,csi100")
    args = ap.parse_args()

    qlib_dir = os.path.abspath(os.path.expanduser(args.qlib_dir))
    inst_dir = os.path.join(qlib_dir, "instruments")
    os.makedirs(inst_dir, exist_ok=True)

    table = load_all_instruments(qlib_dir)
    print(f"本地数据集标的数: {len(table)}")

    for pool in [p.strip() for p in args.pools.split(",") if p.strip()]:
        if pool not in POOLS:
            print(f"跳过未知股票池: {pool}")
            continue
        index_code, name = POOLS[pool]
        try:
            cons = fetch_cons(index_code)
        except Exception as e:
            print(f"{pool}({name}): 成分股获取失败 {type(e).__name__}: {e}")
            continue

        lines = []
        missing = []
        for sym in cons:
            if sym in table:
                start, end = table[sym]
                lines.append(f"{sym}\t{start}\t{end}")
            else:
                missing.append(sym)

        path = os.path.join(inst_dir, f"{pool}.txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(
            f"{pool}({name}): 成分股 {len(cons)} 只, 命中本地数据 {len(lines)} 只, "
            f"缺失 {len(missing)} 只 -> {path}"
        )
        if missing:
            print(f"    缺失样例: {missing[:5]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

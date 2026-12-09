"""导出板块 K 线到 TSP ext-data (供形态标注图使用)。

## 为什么需要这个

TSP 的 `/api/kline/daily` 依赖数据管线的"日K完整性状态"。当某一天的
快照未定版 (盘中数据) 或指数数据源故障时, 状态会阻塞**所有**标的的 K 线查询:

```
RuntimeError: 日K获取失败: 000001.SH, 000300.SH, 000905.SH, 399001.SZ, 399006.SZ
→ 修补失败 → 状态永远清不掉 → /kline/daily 对所有标的报 daily_integrity
```

形态标注图是纯展示功能, 不该被数据管线的运维状态阻塞。
本脚本把板块 K 线直接导出成 ext-data 表, 前端从 ext-data 读,
完全绕开 `/kline/daily` —— 也顺带避开了指数源故障的影响。

## 输出

`ext_pattern_kline` (snapshot 模式):
列 = symbol, date, open, high, low, close, volume, amount, name, tag

⚠️ 数据量: 814,660 行 × 10 列。前端按 symbol 过滤拉取
(ext-data 的 filter 参数支持 `字段:值1|值2`)。
"""
from __future__ import annotations
import sys

import json
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
SECTOR_DAILY = ROOT / "data" / "sector_index" / "daily.parquet"
OUT_DIR = ROOT / "external" / "tick-stock-panel" / "data" / "ext_data"
TABLE_ID = "ext_pattern_kline"


def main() -> int:
    print("读取板块日线 ...")
    df = pl.read_parquet(SECTOR_DAILY).rename({"thscode": "symbol"})
    print(f"  {df.height} 行, {df['symbol'].n_unique()} 个板块")
    print(f"  {df['date'].min()} ~ {df['date'].max()}")

    out = df.select([
        "symbol", "date", "open", "high", "low", "close",
        "volume", "amount", "name", "tag",
    ]).sort(["symbol", "date"])

    target = OUT_DIR / TABLE_ID
    target.mkdir(parents=True, exist_ok=True)
    out.write_parquet(target / "part.parquet")

    fields = []
    for c in out.columns:
        t = out[c].dtype
        if t in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64):
            dtype = "int"
        elif t in (pl.Float32, pl.Float64):
            dtype = "float"
        elif t == pl.Boolean:
            dtype = "bool"
        elif t == pl.Date:
            dtype = "date"
        else:
            dtype = "string"
        fields.append({"name": c, "dtype": dtype, "label": c})

    (target / "config.json").write_text(json.dumps({
        "id": TABLE_ID,
        "label": "板块K线(形态标注用)",
        # ⚠️ 必须是 "snapshot": ext-data 只支持 snapshot / timeseries / dimension,
        #    未知 mode 会走 timeseries 路径 (data/ext_data/{id}/timeseries/**),
        #    找不到数据 → API 返回 total=0。
        "mode": "snapshot",
        "fields": fields,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"已写出 {target} ({out.height} 行, {len(fields)} 列)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

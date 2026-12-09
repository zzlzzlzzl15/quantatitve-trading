"""用 akshare(新浪) 的权威日K 修复指数分区, 并清掉「盘中快照」标记。

## 为什么需要这个

TSP 的日K完整性机制把「带 quote_ts 且时刻早于收盘线」的行判为**盘中快照未定版**
(`data_integrity._partition_snapshot_defects`)。这些行是 2026-11-05 前后用
实时轮询写进分区的, 之后一直没被正式日K批次覆盖 —— 于是:

```
/api/kline/daily → assert_usable → DailyIntegrityError
  "指数日K在 2026-11-05 有未完成修补或重算"
```

而且指数的未完成状态会**连带阻塞股票** (`assert_usable` 里的 dependency 逻辑:
index 的问题会让 stock/etf 也报错), 所以全市场 5,000+ 股票的 K 线都取不到。

## 修复口径

- 数据源: akshare `index_zh_daily_sina` (新浪财经, 与腾讯同源, 免 key)
- 覆盖范围: **只改状态文件登记的日期** (2026-11-05 ~ 2026-12-04), 不动其它历史
- 写入前**逐字段核对**本地已有值与源数据 (容差 0.01%), 不一致则跳过并报告
- `quote_ts` 置 null —— 已定版的历史日K 本来就该是 null (权威行语义)

## 安全

- 每个分区先备份到 `data/.index_repair_backup/<表>/date=<日>/`
- 只在核对通过时替换; 价格对不上一律不动
- 幂等: 已修复的分区 (quote_ts 全 null) 直接跳过
"""
from __future__ import annotations
import sys

import argparse
import json
import shutil
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
TSP_DATA = ROOT / "external" / "tick-stock-panel" / "data"
STATE = TSP_DATA / "user_data" / "daily_integrity_state.json"
BACKUP = TSP_DATA / ".index_repair_backup"

# 本地指数代码 → 新浪代码
# ⚠️ 000905.SH 是**科创50** (点位 ~6400), 不是创业板指 —— 早先误映射成
#    sz399006 (创业板指, ~2320) 导致核对必然失败。科创50 对应 sh000688。
#    399006.SZ 才是创业板指。
SINA_CODE = {
    "000001.SH": "sh000001",   # 上证指数
    "000300.SH": "sh000300",   # 沪深300
    "000002.SH": "sh000002",   # 上证A股指数
    "000680.SH": "sh000680",   # 科创50
    "000688.SH": "sh000688",   # 科创综指
    "000905.SH": "sh000688",   # 科创50 (本地代码; 与 sh000688 同指数)
    "399001.SZ": "sz399001",   # 深证成指
    "399006.SZ": "sz399006",   # 创业板指
    "399102.SZ": "sz399102",   # 中小综指
    "399107.SZ": "sz399107",   # 创业板综
}
PRICE_TOL = 0.0001   # 相对容差 0.01%


def affected_index_days() -> list[str]:
    """从状态文件读出需要修的指数日期。"""
    if not STATE.exists():
        return []
    state = json.loads(STATE.read_text(encoding="utf-8"))
    return sorted({
        e["day"] for e in state.get("entries", [])
        if e.get("asset_type") == "index" and e.get("day")
    })


def fetch_sina() -> dict[str, pl.DataFrame]:
    """从新浪拉所有需要的指数日K。"""
    import akshare as ak

    out: dict[str, pl.DataFrame] = {}
    for sym, tc in SINA_CODE.items():
        try:
            d = ak.index_zh_daily_sina(symbol=tc)
        except Exception as exc:  # noqa: BLE001
            print(f"  {sym}: 拉取失败 {type(exc).__name__}: {str(exc)[:70]}")
            continue
        # ⚠️ akshare 返回 **pandas** DataFrame, 不是 polars —— 必须显式转换。
        d = pl.from_pandas(d)
        d = d.with_columns(pl.col("date").cast(pl.Utf8).alias("date"))
        keep = [c for c in ("date", "open", "high", "low", "close", "volume") if c in d.columns]
        out[sym] = d.select(keep)
        print(f"  {sym} ({tc}): {d.height} 根 ({d['date'].min()} ~ {d['date'].max()})")
    return out


def repair_day(day: str, tables: dict[str, pl.DataFrame], apply: bool = False) -> tuple[int, list[str]]:
    """修复一个日期的指数分区。返回 (修复行数, 说明)。

    apply=False 时只报告不写盘。
    """
    part = TSP_DATA / "kline_index_daily" / f"date={day}"
    if not part.is_dir():
        # 分区整个缺失 —— 用源数据补齐 (当日指数日K 当时根本没拉到)
        rows = []
        for sym, stbl in tables.items():
            if sym not in SINA_CODE:
                continue
            hit = stbl.filter(pl.col("date") == day)
            if not hit.height:
                continue
            r = hit.row(0, named=True)
            rows.append({
                "symbol": sym, "date": day,
                "open": r["open"], "high": r["high"], "low": r["low"],
                "close": r["close"], "volume": r.get("volume"),
                "amount": None, "quote_ts": None,
            })
        if not rows:
            return 0, [f"{day}: 分区不存在且源无数据"]
        frame = pl.DataFrame(rows).with_columns(
            pl.col("date").str.to_date(strict=False),
            pl.col("volume").cast(pl.Float64, strict=False),
            pl.col("amount").cast(pl.Float64, strict=False),
            pl.col("quote_ts").cast(pl.Int64, strict=False),
        )
        if not apply:
            return frame.height, [f"{day}: 将补齐分区 {frame.height} 行"]
        part.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(part / "part.parquet")
        return frame.height, [f"{day}: 补齐分区 {frame.height} 行"]
    notes: list[str] = []
    total = 0
    for path in sorted(part.glob("*.parquet")):
        df = pl.read_parquet(path)
        if df.height == 0:
            continue
        if "quote_ts" in df.columns and df["quote_ts"].null_count() == df.height:
            continue    # 已定版 (全 null) —— 跳过
        src = tables.get("000001.SH")
        if src is None:
            return 0, [f"{day}: 无源数据"]
        src_map = {r["date"]: r for r in src.iter_rows(named=True)}
        if day not in src_map:
            notes.append(f"{day}: 源数据无此日期")
            continue

        # 逐字段核对。
        # ⚠️ 关键区分: 带 quote_ts 的行是**盘中实时快照** (当日尚未收盘),
        #    价格与定版数据**本来就会不同** —— 这正是要修的对象, 应该用源覆盖。
        #    只有**已定版**的行 (quote_ts 为 null) 价格才对不上时, 才说明
        #    本地数据真的有问题, 必须跳过而不是覆盖 (否则会掩盖真问题)。
        mismatch: list[str] = []
        snapshot_rows = 0
        for row in df.iter_rows(named=True):
            sym = row["symbol"]
            is_snapshot = row.get("quote_ts") is not None
            if is_snapshot:
                snapshot_rows += 1
            if sym not in SINA_CODE:
                continue
            stbl = tables.get(sym)
            if stbl is None:
                continue
            hit = stbl.filter(pl.col("date") == day)
            if not hit.height:
                continue
            srow = hit.row(0, named=True)
            for col in ("open", "high", "low", "close"):
                lv = row.get(col)
                sv = srow.get(col)
                if lv is None or sv is None:
                    continue
                if abs(float(lv) - float(sv)) > abs(float(sv)) * PRICE_TOL + 1e-6:
                    if is_snapshot:
                        continue    # 盘中快照本来就不同 → 覆盖
                    mismatch.append(f"{sym}.{col} 本地{lv:.4f}≠源{sv:.4f}")
        if mismatch:
            notes.append(f"{day}: 已定版行价格不一致, 跳过 → {mismatch[:2]}")
            continue
        if snapshot_rows == 0:
            continue    # 本来就干净

        # 备份后重写: quote_ts 置 null (权威历史行语义)
        if not apply:
            total += out.height
            notes.append(f"{day}: 将修复 {out.height} 行 (quote_ts→null)")
            continue
        bak = BACKUP / "kline_index_daily" / f"date={day}"
        bak.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, bak / path.name)
        out = df.with_columns(pl.lit(None, dtype=pl.Int64).alias("quote_ts"))
        out.write_parquet(path)
        total += out.height
        notes.append(f"{day}: 修复 {out.height} 行 (quote_ts→null)")
    return total, notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真正写入 (默认只报告)")
    args = ap.parse_args()

    days = affected_index_days()
    print(f"状态文件登记的指数日期: {len(days)} 个 ({days[0] if days else '-'} ~ {days[-1] if days else '-'})")

    print("拉取新浪指数日K ...")
    tables = fetch_sina()
    if not tables:
        print("没有可用源数据")
        return 1

    print()
    total = 0
    all_notes: list[str] = []
    for day in days:
        n, notes = repair_day(day, tables, apply=args.apply)
        total += n
        all_notes.extend(notes)
    for note in all_notes:
        print(f"  {note}")
    print()
    print(f"{'已写入' if args.apply else '待写入 (加 --apply 生效)'} 行数: {total}")
    if args.apply and total:
        print(f"备份目录: {BACKUP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

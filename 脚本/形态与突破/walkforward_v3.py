"""基于全量扫描的严格 walk-forward 白名单 (v3)。

## 纪律

每年用的白名单**只能用该年之前的数据**算出来:
- 2023 年的白名单只看 2022 年的数据
- 2024 年的白名单只看 2022-2023 的数据
- ...

任何用到当年数据的白名单都是**未来函数**。

## 输出

`reports/pattern_events/yearly_whitelists_v3.json`:
```json
{
  "2023": {"buy": {"double_bottom|minor": 30.0, ...}, "avoid": [...]},
  "2024": {...},
  ...
}
```
格式与 `e2e_backtest.py --scorecard-json` 期望的一致 (见该脚本的读取逻辑)。
"""
from __future__ import annotations
import sys

import json
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
EVENTS = ROOT / "reports" / "pattern_events" / "sector_breakouts_v2.parquet"
REGIME = ROOT / "reports" / "market_regime" / "regime_daily.csv"
OUT = ROOT / "reports" / "pattern_events" / "yearly_whitelists_v3.json"

HORIZON = 10
FEE = 0.0011 + 0.002
MIN_SAMPLES = 100
MIN_T = 2.0


def load_events() -> pl.DataFrame:
    ev = pl.read_parquet(EVENTS)
    daily = pl.read_parquet(ROOT / "data/sector_index/daily.parquet").rename({"thscode": "symbol"})
    daily = daily.sort(["symbol", "date"]).with_columns(
        (pl.col("close").shift(-(HORIZON + 1)) / pl.col("open").shift(-1) * (1 - FEE) - 1)
        .alias("fwd")
    )
    ev = ev.join(daily.select(["symbol", "date", "fwd"]),
                 left_on=["symbol", "breakout_date"], right_on=["symbol", "date"], how="left")
    reg = pl.read_csv(REGIME).select(pl.col("date").alias("breakout_date"), pl.col("state"))
    reg = reg.with_columns(pl.col("breakout_date").str.to_date(strict=False))
    ev = ev.join(reg, on="breakout_date", how="left")
    return ev.with_columns(
        pl.col("state").str.slice(0, 2).alias("st"),
        pl.col("breakout_date").cast(pl.Utf8).str.slice(0, 4).alias("year"),
    )


def t_stat(ex: pl.Series) -> float:
    if len(ex) < MIN_SAMPLES or not ex.std():
        return 0.0
    return float(ex.mean() / (ex.std() / len(ex) ** 0.5))


def mine(train: pl.DataFrame) -> tuple[dict, list]:
    """从训练集挖白名单。返回 (buy_weights, avoid_keys)。"""
    buy: dict[str, float] = {}
    avoid: list[str] = []
    for (pattern, scale), g in train.group_by(["pattern", "scale"]):
        direction = g["direction"][0]
        s3 = g.filter(pl.col("st") == "S3")["fwd"].drop_nulls()
        if len(s3) < MIN_SAMPLES:
            continue
        t = t_stat(s3)
        m = float(s3.mean())
        key = f"{pattern}|{scale}"
        if direction == "bottom":
            if t >= MIN_T:
                # 权重 = S3 平均收益(%) × 置信度(min(t/3, 1))
                buy[key] = round(m * 100 * min(t / 3.0, 1.0), 2)
        else:
            if t <= -MIN_T:
                avoid.append(key)
    return buy, avoid


def main() -> int:
    ev = load_events()
    years = sorted(ev["year"].unique().to_list())
    out: dict[str, dict] = {}
    print("=== 严格 walk-forward 白名单 (每年只用之前的数据) ===\n")
    for y in years:
        train = ev.filter(pl.col("year") < y)
        if train.height < MIN_SAMPLES:
            print(f"  {y}: 训练样本不足 ({train.height}), 跳过")
            continue
        buy, avoid = mine(train)
        out[y] = {"buy": buy, "avoid": avoid}
        print(f"  {y}: 训练 {train.height} 事件 → 买点 {len(buy)} 个, 回避 {len(avoid)} 个")
        if buy:
            top = sorted(buy.items(), key=lambda kv: -kv[1])[:3]
            print(f"       权重前三: {', '.join(f'{k}={v:.1f}' for k, v in top)}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

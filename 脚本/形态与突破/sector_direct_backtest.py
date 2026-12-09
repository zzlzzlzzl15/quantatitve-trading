"""直接买板块指数 —— 不做个股选股的回测。

## 动机

`脚本/形态与突破/selection_direction_test.py` 发现: 板块形态买点后,
**板块内 5 个动量分组全部为正** (H=40 超额 +3.0% ~ +6.0%, 5/5 年正)。
也就是说收益并不集中在任何一组 —— 端到端却必须只取 top-5, 放弃 4/5 的股票。

**如果板块内所有股票都跑赢, 那就不该选股, 该整体买入板块。**

本脚本在板块指数层面直接回测:
- 信号: 已验证的底部形态颈线突破 (pat_entry=1)
- 持仓: 命中板块等权, 最多 N 个
- 成本: 与个股回测一致 (佣金万2.5 + 印花税0.05% + 滑点10bp)
- 口径: 信号日收盘后可知, T+1 开盘买入

## 与端到端个股回测对比

这是判断"事件研究与端到端落差来自选股"的关键对照。
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
SECTOR_PARQUET = ROOT / "data" / "sector_index" / "daily.parquet"
SIGNAL_PARQUET = ROOT / "external/tick-stock-panel/data/sector_pattern_signal/part.parquet"

FEE_BUY = 0.0003
FEE_SELL = 0.0008 + 0.0005
SLIPPAGE = 0.001

HOLD_DAYS = 10
MAX_POSITIONS = 5
INITIAL = 100_000.0


def load_sector_daily() -> pl.DataFrame:
    df = pl.read_parquet(SECTOR_PARQUET)
    df = df.rename({"thscode": "sector"}).sort(["sector", "date"])
    return df.with_columns(
        # 未来 H 日收益 (T+1 开盘买入, T+H+1 开盘卖出)
        (pl.col("close").shift(-(HOLD_DAYS + 1)) / pl.col("open").shift(-1) - 1).alias("fwd")
    )


def main() -> int:
    sector = load_sector_daily()
    print(f"板块指数 {sector.height} 行 / {sector['sector'].n_unique()} 个板块")

    sig = (
        pl.read_parquet(SIGNAL_PARQUET)
        .filter(pl.col("pat_entry") == 1)
        .select(["sector", "date", "pat_score", "pattern", "scale"])
        .unique(subset=["sector", "date"])
    )
    print(f"买点事件 {sig.height} 个")

    # 板块自身的前向收益
    joined = sig.join(sector.select(["sector", "date", "fwd"]), on=["sector", "date"], how="inner")
    print(f"联结后 {joined.height} 个事件\n")

    joined = joined.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 4).alias("year"))

    print("=== 板块指数自身的前向收益 (H=%d 日, 毛) ===" % HOLD_DAYS)
    ex = joined["fwd"].drop_nulls()
    t = ex.mean() / (ex.std() / ex.len() ** 0.5)
    print(f"  n={ex.len()}  平均 {ex.mean()*100:+.3f}%  t={t:+.2f}")
    print()
    print("=== 逐年 ===")
    for year in sorted(joined["year"].unique().to_list()):
        sub = joined.filter(pl.col("year") == year)["fwd"].drop_nulls()
        if len(sub) < 10:
            print(f"  {year}: n={len(sub)} (样本不足)")
            continue
        tt = sub.mean() / (sub.std() / sub.len() ** 0.5)
        print(f"  {year}: n={len(sub):<5} 平均 {sub.mean()*100:+.3f}%  t={tt:+.2f}")
    print()

    # 模拟组合: 容量受限, 最多同时持有 MAX_POSITIONS 个板块, 持有 HOLD_DAYS 日
    print("=== 组合模拟 (最多同时持有 %d 个板块, 持有 %d 日) ===" % (MAX_POSITIONS, HOLD_DAYS))
    # ⚠️ 必须避免的两个错误:
    # (1) 把每日 H 日收益直接累加 —— 同一笔资金被算 HOLD_DAYS 次。
    # (2) 忽略容量 —— 每日中位 3 个信号 × 持有 10 日 = 同时持仓约 30 个,
    #     远超"最多 5 个", 等于偷偷加了 6 倍杠杆。
    #
    # 做法: 按**交易日**建时间轴, 维护持仓队列。
    #   - 信号日 D 收盘后可知 → D+1 开盘买入 (T+1)
    #   - 持有 HOLD_DAYS 个交易日 → 平仓, 收益计入平仓日
    #   - 每天释放到期仓位, 再按 pat_score 从高到低补仓, 超出容量的信号丢弃
    #   - 每日组合收益 = 当日到期仓位的净收益 / MAX_POSITIONS (其余仓位未实现)
    trade_days = sorted(sector["date"].unique().to_list())
    day_index = {d: i for i, d in enumerate(trade_days)}
    # 候选: 每天按 pat_score 降序取前 MAX_POSITIONS 个 (分数相同时按板块名稳定排序)
    picked = (
        joined.filter(pl.col("fwd").is_not_null())
        .with_columns(
            pl.col("pat_score")
            .rank("ordinal", descending=True)
            .over("date")
            .alias("rk"),
            pl.col("sector").alias("_s"),
        )
        .filter(pl.col("rk") <= MAX_POSITIONS)
    )
    # ⚠️ Polars v2: group_by 迭代的 key 是 **tuple**, 不是标量。
    by_day = {
        (d[0] if isinstance(d, (list, tuple)) else d): g
        for d, g in picked.group_by("date")
    }
    open_slots: list = []   # [(平仓交易日索引, 净收益)]
    cash_ret: list = []
    for idx, day in enumerate(trade_days):
        # 1) 今天到期的仓位, 收益今天计入
        due = [s for s in open_slots if s[0] == idx]
        open_slots = [s for s in open_slots if s[0] != idx]
        r_today = (sum(s[1] for s in due) / MAX_POSITIONS) if due else 0.0
        # 2) 空出仓位后, 用**明天**的信号补仓 (T+1 开盘买入)
        slots_free = MAX_POSITIONS - len(open_slots)
        if slots_free > 0 and day in by_day:
            grp = by_day[day].sort("pat_score", descending=True)
            for row in grp.head(slots_free).iter_rows(named=True):
                net = row["fwd"] - FEE_BUY - FEE_SELL - 2 * SLIPPAGE
                open_slots.append((idx + 1 + HOLD_DAYS, net))
        cash_ret.append((day, r_today))
    daily = pl.DataFrame(cash_ret, schema=["date", "ret"], orient="row")
    r = daily["ret"]
    if len(r):
        nav = (1 + r).cum_prod()
        dd = (nav / nav.cum_max() - 1)
        sharpe = r.mean() / r.std() * (252 ** 0.5) if r.std() else 0.0
        total = float(nav[-1]) - 1.0
        annual = float(nav[-1]) ** (252 / len(daily)) - 1.0
        print(f"  模拟交易日 {len(daily)} | 平均每日 {r.mean()*100:+.4f}%")
        print(f"  累计 {total*100:+.2f}%  最大回撤 {dd.min()*100:.2f}%  夏普 {sharpe:.2f}")
        print(f"  年化 {annual*100:+.2f}%")
        print()
        print("  逐年:")
        daily_y = daily.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 4).alias("year"))
        for year in sorted(daily_y["year"].unique().to_list()):
            sub = daily_y.filter(pl.col("year") == year)["ret"]
            if len(sub) < 5 or not sub.std():
                continue
            nav_y = (1 + sub).cum_prod()
            t = sub.mean() / sub.std() * (len(sub) ** 0.5)
            print(f"    {year}: n={len(sub):<4} 平均 {sub.mean()*100:+.3f}%  t={t:+.2f}  累计 {(float(nav_y[-1])-1)*100:+.2f}%")
    print()
    print("=== 对照: 个股端到端 (同一板块信号) ===")
    print("  追高选股  累计 -70.22%   (walk-forward -69.77%)")
    print("  反向选股  累计 +13.63%   (walk-forward -10.49%)")
    print("  若本节结果显著好于两者, 说明**落差来自选股**, 应改为直接买板块。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

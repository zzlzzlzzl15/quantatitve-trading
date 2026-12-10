"""抓取 ETF 日线数据 (新浪源) —— S17 的数据基础。

## 为什么用新浪而不是东方财富

`ak.fund_etf_spot_em()` 走东方财富 push2 接口, 本机 IP 已被限流
(Push2RateLimitError)。新浪的 `fund_etf_category_sina` 正常可用。

## 抓哪些 ETF

按**资产类别**选代表 (同类别取成交额最大的几只, 避免幸存者偏差):

    红利/低波   红利ETF / 红利低波ETF  ← A 股低波/低波因子的 ETF 载体
    宽基        沪深300 / 上证50 / 中证500 / 创业板
    黄金        黄金ETF  ← 与股票低相关的避险资产
    债券        短融ETF / 十年国债ETF  ← 底仓
    商品        豆粕ETF / 有色ETF

## 落盘

    data/etf_daily/<code>.csv   date, open, high, low, close, volume

## 用法

    .venv/bin/python 脚本/数据获取/抓取ETF日线.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "etf_daily"

# 类别 → 关键词 (取每个类别成交额最大的 N 只)
CATEGORIES = {
    # 每类取成交额最大的 N 只 —— 规模大的基金流动性好、跟踪误差小、存活久
    "红利低波": (["红利低波ETF", "红利ETF", "红利质量ETF", "红利低波100"], 5),
    "宽基": (["沪深300ETF", "上证50ETF", "中证500ETF", "创业板ETF", "科创50ETF"], 5),
    "黄金": (["黄金ETF"], 2),
    "债券": (["短融ETF", "十年国债ETF", "国债ETF", "政金债ETF", "城投债ETF"], 4),
    "商品": (["豆粕ETF", "有色金属ETF", "能源ETF", "化工ETF", "能源化工ETF"], 3),
}

MIN_AMOUNT = 5e7     # 日成交额下限 (元), 滤掉流动性差的


def fetch_etf_history(code: str) -> pd.DataFrame | None:
    """用新浪接口取单只 ETF 的日线。"""
    import akshare as ak
    try:
        df = ak.fund_etf_hist_sina(symbol=code)
    except Exception as e:  # noqa: BLE001
        print(f"    {code} 抓取失败: {type(e).__name__}: {str(e)[:80]}")
        return None
    if df is None or df.empty:
        return None
    df = df.rename(columns={"date": "date", "open": "open", "high": "high",
                             "low": "low", "close": "close", "volume": "volume"})
    keep = [c for c in ("date", "open", "high", "low", "close", "volume", "amount")
            if c in df.columns]
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    return df


def main() -> int:
    import akshare as ak
    print("获取 ETF 列表 (新浪) ...", flush=True)
    lst = ak.fund_etf_category_sina(symbol="ETF基金")
    lst["代码"] = lst["代码"].astype(str)
    lst["名称"] = lst["名称"].astype(str).fillna("")
    print(f"  共 {len(lst)} 只")
    # ⚠️ 新浪的快照**没有成交额** (全是 0) —— 流动性要用历史数据判定,
    #    所以这里多取候选, 抓完日线再按成交额筛。

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 每个类别多取候选 (抓完日线再按成交额挑最大的 N 只)
    picked: dict[str, list[tuple[str, str]]] = {}
    for cat, (kws, n) in CATEGORIES.items():
        sub = lst[lst["名称"].apply(lambda x: any(k in x for k in kws))]
        # 同名多只 → 只取代码最小的一批 (老基金通常规模大、成立早)
        picked[cat] = list(zip(sub["代码"], sub["名称"]))
        print(f"\n  【{cat}】候选 {len(picked[cat])} 只")

    print("\n抓取日线 ...", flush=True)
    fetched: dict[str, list[dict]] = {}
    for cat, items in picked.items():
        rows = []
        for code, name in items:
            df = fetch_etf_history(code)
            if df is None or df.empty:
                continue
            amt = float(df["amount"].tail(60).mean()) if "amount" in df.columns else 0.0
            rows.append({"code": code, "name": name, "df": df, "amt60": amt})
            time.sleep(0.25)   # 别打太快
        # 按近 60 日成交额排序, 取前 N 只
        rows.sort(key=lambda r: -r["amt60"])
        keep = rows[:CATEGORIES[cat][1]]
        fetched[cat] = keep
        print(f"\n  【{cat}】按成交额选出 {len(keep)} 只:")
        for r in keep:
            print(f"    {r['code']:<10} {r['name']:<24} 近60日均成交额 "
                  f"{r['amt60']:>14,.0f} 元  {len(r['df'])} 行")

    print("\n落盘 ...", flush=True)
    ok = []
    for cat, items in fetched.items():
        for r in items:
            code = r["code"]
            sym = code.replace("sz", "SZ").replace("sh", "SH")
            out = OUT_DIR / f"{sym}.csv"
            r["df"].to_csv(out, index=False)
            ok.append({"category": cat, "code": code, "symbol": sym,
                       "name": r["name"], "rows": len(r["df"]),
                       "amt60": r["amt60"],
                       "start": str(r["df"]["date"].iloc[0]),
                       "end": str(r["df"]["date"].iloc[-1])})
            print(f"  ✅ {sym:<10} {r['name']:<24} {len(r['df']):>5} 行  "
                  f"{r['df']['date'].iloc[0]} ~ {r['df']['date'].iloc[-1]}")

    import json
    meta = OUT_DIR / "meta.json"
    meta.write_text(json.dumps(ok, ensure_ascii=False, indent=2))
    print(f"\n共落盘 {len(ok)} 只 ETF, 清单 {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

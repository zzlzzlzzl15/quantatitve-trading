"""ETF 日线数据的**复权校正**。

## 问题

新浪的 ETF 历史数据是**不复权**的, 遇到基金份额折算/分红会出现假跳变:

    SH510500 (中证500ETF南方)  2015-04-15  +248.55%   ← 份额折算, 不是真收益
    SH512890 (红利低波ETF柏瑞)  2021-10-25  -51.10%   ← 同上

若直接用 pct_change 算收益, 组合净值会被这些假跳变**彻底污染**
(中证500ETF 的年化波动被算成 72% —— 实际约 22%)。

## 识别假跳变

ETF 单日涨跌有制度上限:
    主板 ETF ±10%, 创业板/科创板 ETF ±20%
所以 |单日收益| > 32% 一定是**折算/分红**, 不是真涨跌。

## 校正方法

    对每个假跳变日:
        ratio = 前收 / 当日收盘      (折算比例)
        把该日**之后**的所有价格 × ratio  (向前调整, 保持历史不变)

    这样得到一条**连续**的复权价格序列, 收益率不失真。

## 输出

    data/etf_daily/<code>_adj.csv   校正后的价格
    data/etf_daily/meta.json         加校正记录
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

ETF_DIR = ROOT / "data" / "etf_daily"
JUMP_THRESHOLD = 0.32      # 单日涨跌幅超过此值 → 判定为折算/分红


def detect_adjustments(df: pd.DataFrame) -> list[dict]:
    """找出假跳变日。"""
    s = df["close"]
    r = s.pct_change()
    bad = r[r.abs() > JUMP_THRESHOLD]
    out = []
    for idx, v in bad.items():
        i = df.index.get_loc(idx)
        if i == 0:
            continue
        prev = float(s.iloc[i - 1])
        cur = float(s.iloc[i])
        out.append({
            "date": str(df["date"].iloc[i])[:10],   # 只留日期部分, 便于对齐
            "raw_return": float(v),
            "prev_close": prev, "close": cur,
            # 折算比例: 把当前价换算回"前一日的计价单位"
            "factor": prev / cur if cur else 1.0,
        })
    return out


def adjust(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """生成复权价格序列 (向后调整, 历史不变)。

    折算日的**当日**价格已经按新计价单位, 所以从该日起(含)往后乘比例。
    """
    df = df.sort_values("date").reset_index(drop=True)
    adj = detect_adjustments(df)
    if not adj:
        return df, []

    out = df.copy()
    # 日期 → 行号 (用同一套表示, 避免字符串格式不一致)
    dates = out["date"].dt.strftime("%Y-%m-%d")
    pos_of = {dstr: i for i, dstr in enumerate(dates)}

    def apply_factor(col: str, out_col: str) -> None:
        vals = out[col].to_numpy().astype(float)
        for a in adj:
            i = pos_of.get(a["date"])
            if i is None:
                continue
            vals[i:] *= a["factor"]
        out[out_col] = vals

    apply_factor("close", "close_adj")
    for col in ("open", "high", "low"):
        if col in out.columns:
            apply_factor(col, f"{col}_adj")
    return out, adj


def main() -> int:
    meta = json.loads((ETF_DIR / "meta.json").read_text())
    report = []
    for m in meta:
        sym = m["symbol"]
        f = ETF_DIR / f"{sym}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df["date"] = pd.to_datetime(df["date"])
        out, adj = adjust(df)
        if adj:
            for a in adj:
                a["symbol"] = sym
                a["name"] = m["name"]
                print(f"  {sym} {m['name'][:18]:<20} {a['date']}  "
                      f"原始 {a['raw_return']:+.2%} → 折算因子 {a['factor']:.4f}")
            out[["date", "open_adj", "high_adj", "low_adj", "close_adj", "volume"]].to_csv(
                ETF_DIR / f"{sym}_adj.csv", index=False)
            report.extend(adj)
        else:
            out[["date", "open", "high", "low", "close", "volume"]].rename(
                columns={"open": "open_adj", "high": "high_adj",
                         "low": "low_adj", "close": "close_adj"}).to_csv(
                ETF_DIR / f"{sym}_adj.csv", index=False)
    (ETF_DIR / "adjustments.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n共校正 {len(report)} 处折算, 写出 *_adj.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

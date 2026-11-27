import akshare as ak
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)

SYM = "sh600000"
START, END = "20100101", "20231118"

raw = ak.stock_zh_a_hist_sina(symbol=SYM, start_date=START, end_date=END, adjust="")
qfq = ak.stock_zh_a_hist_sina(symbol=SYM, start_date=START, end_date=END, adjust="qfq")
fac = ak.stock_zh_a_hist_sina(symbol=SYM, start_date=START, end_date=END, adjust="qfq-factor")

print("raw :", raw.shape, list(raw.columns))
print("fac :", fac.shape, list(fac.columns))

# 复权因子为事件级 step function: 按日取 <= 当日的最近一次事件
ev_dates = pd.to_datetime(fac["date"], errors="coerce").astype("datetime64[ns]").to_numpy()
ev_vals = pd.to_numeric(fac["qfq_factor"], errors="coerce").to_numpy(dtype="float64")
order = np.argsort(ev_dates)
ev_dates, ev_vals = ev_dates[order], ev_vals[order]

day_dates = pd.to_datetime(raw["date"]).astype("datetime64[ns]").to_numpy()
idx = np.searchsorted(ev_dates, day_dates, side="right") - 1
daily_factor = np.where(idx >= 0, ev_vals[np.clip(idx, 0, None)], np.nan)
daily_factor = pd.Series(daily_factor).ffill().bfill().to_numpy()

raw_close = raw["close"].to_numpy(dtype="float64")
qfq_close = qfq["close"].to_numpy(dtype="float64")

check = pd.DataFrame(
    {
        "date": pd.to_datetime(raw["date"]),
        "raw_close": raw_close,
        "qfq_close": qfq_close,
        "factor": daily_factor,
    }
)
check["raw_x_factor"] = check["raw_close"] * check["factor"]
check["diff_pct"] = (check["qfq_close"] - check["raw_x_factor"]).abs() / check["raw_close"]

print()
print(check.head(4).to_string())
print(check.tail(4).to_string())
print()
print("最大相对误差:", f"{check['diff_pct'].max():.3e}")
print("qfq_close == raw_close * factor ?", bool(check["diff_pct"].max() < 1e-6))

# vwap = 成交额 / 成交量
raw["vwap"] = raw["amount"].astype("float64") / raw["volume"].astype("float64")
in_range = ((raw["vwap"] >= raw["low"]) & (raw["vwap"] <= raw["high"])).mean()
print()
print("vwap 前3行:")
print(raw[["date", "close", "vwap"]].head(3).to_string())
print(f"vwap 落在 [low, high] 内的比例: {in_range:.4f}")
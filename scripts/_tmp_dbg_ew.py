#!/usr/bin/env python3
"""临时 debug: 定位 equal_weight 两种写法为何结果不同."""
import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")
T0, T1 = pd.Timestamp("2019-12-31"), pd.Timestamp("2026-11-17")
cal = pd.DatetimeIndex(
    pd.to_datetime(pd.read_csv(f"{BASE}/calendars/day.txt", sep="\t", header=None)[0])
)
full = cal[(cal >= T0) & (cal <= T1)]


def read_close(sym):
    p = f"{BASE}/features/{sym}/close.day.bin"
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    raw = np.fromfile(p, dtype="<f4")
    si = int(raw[0])
    d = raw[1:]
    return pd.Series(d, index=cal[si: si + len(d)])


csi = pd.read_csv(
    f"{BASE}/instruments/csi300.txt", sep="\t", header=None, names=["sym", "s", "e"]
)

frames = {}
for sym in csi["sym"]:
    c = read_close(sym)
    if c.empty:
        continue
    w = c[(c.index >= T0) & (c.index <= T1)]
    if len(w) < 30:
        continue
    frames[sym] = w.reindex(full)

mat = pd.DataFrame(frames)
mat = mat.loc[:, ~mat.columns.duplicated()]
print("mat shape", mat.shape, "index", mat.index[0], mat.index[-1])

r = mat.pct_change()
r = r.where(mat.notna() & mat.shift(1).notna())

# 找出哪些股票会触发退市清算
arr_all = mat.to_numpy()
trigger = []
for ci, sym in enumerate(mat.columns):
    arr = arr_all[:, ci]
    valid = np.flatnonzero(~np.isnan(arr))
    if len(valid) == 0:
        continue
    last_i = int(valid[-1])
    if last_i + 1 < len(full):
        trigger.append((sym, str(full[last_i]), str(full[last_i + 1])))
print("触发清算的股票数:", len(trigger))
for t in trigger[:10]:
    print("   ", t)

r2 = r.copy()
for ci, sym in enumerate(mat.columns):
    arr = arr_all[:, ci]
    valid = np.flatnonzero(~np.isnan(arr))
    if len(valid) == 0:
        continue
    last_i = int(valid[-1])
    if last_i + 1 < len(full):
        r2.loc[full[last_i + 1], sym] = -1.0

r2 = r2.fillna(0.0)
ew = r2.mean(axis=1)
print("含清算 累计 %.6f  min_daily %.6f" % ((1 + ew).cumprod().iloc[-1] - 1, ew.min()))
print("清算后 ew 有 -1 的天数:", int((ew < -0.9).sum()))
bad = ew[ew < -0.9]
print(bad.head())

# 不含清算
r3 = r.fillna(0.0)
ew3 = r3.mean(axis=1)
print("不含清算 累计 %.6f" % ((1 + ew3).cumprod().iloc[-1] - 1))

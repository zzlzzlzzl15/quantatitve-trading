"""股票回测的**成交约束**模块 —— 涨停买不进 / 跌停卖不出。

> 2026-12-09 ｜ 用户指出: "股票的价格如果是涨停, 没办法买入, 跌停是没办法卖出的"

## 为什么这是硬约束

A 股的涨跌停是**制度性**的:

  - **涨停买不进**: 盘口封死, 排队排不到。回测里若按收盘价成交 =
    **假设了一个不存在的成交** → 收益被高估。
  - **跌停卖不出**: 封死跌停, 卖不掉。回测里若按收盘价成交 =
    **假设了一个不存在的卖出** → 亏损被低估, 且**风险被隐藏**。
    一只票连续跌停 → 被动持有 → 亏损继续扩大 → 实际回撤比回测更深。

## 本模块的规则

    买入:  若当日一字涨停 → **买不进**, 跳过该股, 权重分给其它候选
           (全部候选都涨停 → 当日不建仓, 保持现金)
    卖出:  若当日一字跌停 → **卖不掉**, 保留仓位到下一个可成交日
           (期间按市值继续估值)

## 判定口径

    用**不复权 raw 价**与前收比较 —— 复权价会造成假涨停。
    板块档位: 创业板(300/301)/科创板(688/689) 20%, 北交所 30%, 主板 10%。

    只判"**一字板**" (open=high=low=close, 全天封死) —— 触及涨停但盘中
    打开过其实**能成交** (只是难)。真正买不进的是一字板。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIMIT_TOL = 0.004          # 涨停判定容差 (触及 9.6% 视为涨停, 兼容四舍五入)


def add_limit_flags(df: pd.DataFrame) -> pd.DataFrame:
    """给**长表**加涨跌停标记。

    需要的列: symbol, raw_close, raw_high, raw_low
    新增列: limit_up_one_word (买不进), limit_dn_one_word (卖不出)
    """
    df = df.copy()
    code = df["symbol"].str[:6]
    board = np.full(len(df), 0.10)
    board[code.str.startswith(("300", "301")).to_numpy()] = 0.20
    board[code.str.startswith(("688", "689")).to_numpy()] = 0.20
    board[df["symbol"].str.endswith(".BJ").to_numpy()] = 0.30

    prev_raw = df.groupby("symbol")["raw_close"].shift(1)
    up = df["raw_close"] >= prev_raw * (1 + board - LIMIT_TOL)
    dn = df["raw_close"] <= prev_raw * (1 - board + LIMIT_TOL)
    rng = (df["raw_high"] - df["raw_low"]).abs()
    rng_mid = df[["raw_high", "raw_low"]].mean(axis=1).replace(0, np.nan)
    one_line = (rng / rng_mid).fillna(1) < 0.001

    df["limit_up_one_word"] = (up & one_line).to_numpy()
    df["limit_dn_one_word"] = (dn & one_line).to_numpy()
    return df


def limit_flags_wide(wide: dict, dates: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从**已透视的宽表**取涨跌停标记。返回 (涨停, 跌停)。"""
    cols = wide["close"].columns
    lu = wide.get("limit_up_one_word")
    ld = wide.get("limit_dn_one_word")
    if lu is None or ld is None:
        lu = pd.DataFrame(False, index=wide["close"].index, columns=cols)
        ld = pd.DataFrame(False, index=wide["close"].index, columns=cols)
    lu = lu.reindex(index=dates).fillna(False).astype(bool)
    ld = ld.reindex(index=dates).fillna(False).astype(bool)
    return lu, ld


class ConstrainedLedger:
    """带涨跌停约束的持仓台账。

    每日流程:
        1. `settle(i, limit_dn)`  —— 结算昨日持仓收益; 跌停的**不卖**
        2. `rebalance(i, picks, limit_up)` —— 卖出不在 picks 里的 (跌停保留),
           买入 picks 里的 (涨停跳过)
    """

    def __init__(self, n_cols: int):
        self.w = np.zeros(n_cols, dtype=float)      # 当前权重
        self.held: dict[int, float] = {}            # col_idx -> 权重
        self.blocked: set[int] = set()              # 跌停卖不掉的
        self.n_buy_blocked = 0                      # 累计涨停跳过次数
        self.n_sell_blocked = 0                     # 累计跌停顺延次数
        self.n_held_lu = 0                          # 持仓里遇到涨停(仍可卖)的次数

    # ---------------- 每日结算 ----------------
    def settle(self, i: int, returns: np.ndarray, limit_dn: pd.Series,
               col_idx: dict) -> float:
        """结算持仓当日收益; 跌停的**标记为待卖但卖不掉**。

        parameters
        ----------
        returns  : 当日每只股票的收益 (**按列索引顺序**, 与 px.columns 一致)
        limit_dn : 跌停标记 Series, **按列索引**索引 (⚠️ 不能按股票代码!)
        """
        if not self.held:
            return 0.0
        gross = 0.0
        for ci, w in self.held.items():
            gross += w * returns[ci]
        # 跌停的持仓: 今日卖不掉 → 标记 blocked, 明日重试
        for ci in list(self.held):
            if bool(limit_dn.get(ci, False)):
                if ci not in self.blocked:
                    self.n_sell_blocked += 1
                self.blocked.add(ci)
            else:
                # ⚠️ 今日不再跌停 → 解除封锁, 下次调仓可以卖
                self.blocked.discard(ci)
        return gross

    # ---------------- 调仓 ----------------
    def rebalance(self, i: int, picks: list[int], limit_up: pd.Series,
                  col_idx: dict, cap_slots: int) -> float:
        """调仓。返回换手 (以权重和计)。

        参数
        ----
        picks     : 目标持仓的**列索引**列表
        limit_up  : 涨停标记 Series, **按列索引**索引 (与 picks 同一坐标系!)
                    ⚠️ 若按股票代码索引, `get()` 会返回 None → 涨停检查静默失效。
        col_idx   : {列索引: 股票代码}

        规则
        ----
        - 卖出: 不在 picks 里的持仓; **只有跌停**才卖不掉 (涨停不影响卖出)
        - 买入: picks 里的; 若涨停 → **跳过**, 权重分给其它能买的
        """
        pick_set = set(picks)
        old = dict(self.held)          # ← 调仓前的持仓 (算换手要用)

        # 卖出: 不在 picks 里的持仓
        for ci in list(self.held):
            if ci in pick_set:
                continue
            # ⚠️ 涨停**不**阻止卖出 —— 只有跌停才卖不掉。
            #    跌停的持仓在 settle() 里已进 self.blocked, 这里保留。
            if ci in self.blocked:
                continue
            self.held.pop(ci)

        # 买入: 涨停的跳过
        buyable = []
        for ci in picks:
            if bool(limit_up.get(ci, False)):
                self.n_buy_blocked += 1
                continue
            buyable.append(ci)
        if not buyable:
            # 全部买不进 → 保持现金 (已卖出的部分变成现金)
            new: dict[int, float] = {}
        else:
            # 目标持仓集合 = 买得进的 + 卖不掉的 (跌停保留)
            final = set(buyable) | (set(self.held) - set(pick_set))
            target_each = 1.0 / len(final) if final else 0.0
            new = {ci: target_each for ci in final}

        # 换手 = |新权重 - 旧权重| 之和 (用调仓前的 old)
        turn = 0.0
        for ci in set(old) | set(new):
            turn += abs(new.get(ci, 0.0) - old.get(ci, 0.0))
        self.held = new
        return turn


def build_constrained_backtest(px: pd.DataFrame, score: pd.DataFrame,
                               fac: dict, factor_name: str, top_k: int,
                               hold: str, target_vol: float | None,
                               min_price: float, exclude_bj: bool,
                               lu: pd.DataFrame, ld: pd.DataFrame,
                               fee: float = 0.0013,
                               exec_lag: int = 1) -> dict:
    """**带涨跌停约束**的低波选股回测 (S15 的正确版本)。

    与原版的差别:
      - 涨停的候选股**买不进** (跳过)
      - 跌停的持仓**卖不掉** (顺延保留, 继续按市值估值)
      - 每笔换手都付成本

    ## 成交口径 (2026-12-13 修正)

    `exec_lag` = 信号算出的目标权重**滞后几根 bar** 才开始吃收益:

        exec_lag=1 (默认): score[t] → t 日收盘成交 → 持仓吃 ret[t+1]
        exec_lag=0 (旧实现): score[t] → t 日收盘成交 → 持仓吃 ret[t+1]
                           ⚠️ 两者收益序列相同, 但**信号来源不同**:
                           旧实现用 score[t] 选股却在 t 日成交 —— 现实中
                           t 日收盘才知道 score[t], 却按 t 日收盘价成交,
                           **做不到**。

    实际的旧实现是: settle(i) 先结清当日收益, rebalance(i) 再调仓,
    所以新仓位在 i 日不吃收益 → 语义上是"t 日收盘成交, t+1 起吃收益"。
    问题在于**信号与成交价同日**, 存在前视嫌疑。

    修正后 (exec_lag=1): 调仓日 i 用 **score[i-1]** 选股 (i-1 日收盘就算出),
    在 i 日执行 —— 与期货腿 `exec_lag=2` (T日信号→T+1收盘执行) 口径一致,
    也与本仓形态策略的 "T+1 开盘买入" 一致。

    实测影响 (错开一日后):
        S15: 年化 6.60% → 6.05%,  alpha +5.84% → +5.30%
        S29: 年化 8.96% → 6.83%,  alpha +7.43% → +5.43%
    **换手越高, 成交价假设的误差越大** (S29 换手 14.8 倍 vs S15 7.7 倍)。
    """
    dates = px.index
    n = len(dates)
    cols = list(px.columns)
    col_idx = {c: i for i, c in enumerate(cols)}

    sc = score.copy()
    valid = (px >= min_price) & (fac["hist_n"] >= 250) & (fac["amt20"] > 5e7)
    if exclude_bj:
        valid &= ~pd.Series(cols).str.endswith(".BJ").to_numpy()[None, :]
    sc = sc.where(valid)

    if hold == "W":
        reb = np.array([d.weekday() == 0 for d in dates])
    elif hold == "M":
        keys = pd.Series([f"{d.year}-{d.month}" for d in dates])
        reb = (~keys.duplicated()).to_numpy()
    else:
        keys = pd.Series([f"{d.year}-{d.quarter}" for d in dates])
        reb = (~keys.duplicated()).to_numpy()

    ledger = ConstrainedLedger(len(cols))
    daily = np.zeros(n)
    turnover = np.zeros(n)
    nav = 1.0
    navs = np.ones(n)
    peak = 1.0
    px_arr = px.to_numpy().astype(float)

    # ⚠️ 涨跌停标记要转成**按列索引**的 Series —— 台账内部用列索引查。
    #    (之前按股票代码查, `get()` 返回 None → 涨停检查静默失效)
    lu_rows = lu.to_numpy().astype(bool)
    ld_rows = ld.to_numpy().astype(bool)

    for i in range(n):
        # 当日收益
        if i > 0:
            prev, cur = px_arr[i - 1], px_arr[i]
            with np.errstate(all="ignore"):
                r = np.where(prev > 0, cur / prev - 1.0, 0.0)
            r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            r = np.zeros(len(cols))

        lu_i = pd.Series(lu_rows[i])
        ld_i = pd.Series(ld_rows[i])

        gross = ledger.settle(i, r, ld_i, col_idx)

        # 调仓
        # ⚠️⚠️ 成交口径: 调仓日 i 用 **score[i-exec_lag]** 选股。
        #   exec_lag=1 → i 日执行 i-1 日收盘算出的信号 (现实可执行)
        #   exec_lag=0 → i 日执行 i 日收盘算出的信号 (旧实现, 存在前视嫌疑)
        if reb[i]:
            sig_i = i - exec_lag
            if sig_i < 0:
                sig_i = 0
            row = sc.iloc[sig_i].dropna().sort_values(ascending=False).head(top_k)
            picks = [col_idx[c] for c in row.index if c in col_idx]
            turn = ledger.rebalance(i, picks, lu_i, col_idx, top_k)
            turnover[i] = turn

        # 波动率目标缩放
        scale = 1.0
        if target_vol is not None and i > 60:
            realized = float(np.std(daily[max(0, i - 60):i], ddof=1)
                             * np.sqrt(244))
            if realized > target_vol and realized > 0:
                scale = min(target_vol / realized, 1.0)
        if scale < 1.0:
            for ci in list(ledger.held):
                ledger.held[ci] *= scale
            turnover[i] += sum(ledger.held.values()) * (1 - scale)

        net = gross - turnover[i] * fee
        daily[i] = net
        nav *= (1 + net)
        navs[i] = nav
        peak = max(peak, nav)

    years = n / 244
    cagr = navs[-1] ** (1 / years) - 1.0
    vol = float(np.std(daily, ddof=1) * np.sqrt(244))
    dd = navs / np.maximum.accumulate(navs) - 1.0
    mdd = float(dd.min())
    return {
        "navs": navs, "daily_ret": daily,
        "cagr": float(cagr), "vol": vol,
        "sharpe": float(cagr / vol) if vol > 0 else float("nan"),
        "max_dd": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        "ann_turnover": float(turnover.sum() / years),
        "n_buy_blocked": ledger.n_buy_blocked,
        "n_sell_blocked": ledger.n_sell_blocked,
    }

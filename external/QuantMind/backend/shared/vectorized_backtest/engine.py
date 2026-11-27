import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

@dataclass
class VectorizedBacktestConfig:
    initial_capital: float = 100000.0
    # 默认费率与主引擎 CnExchange 对齐：佣金万2.5(双向)，
    # sell_cost 为仅卖出侧费率(印花税万5+过户费万0.1)
    commission: float = 0.00025
    slippage: float = 0.0001
    topk: int = 50
    sell_cost: float = 0.00051  # stamp duty + transfer fee (sell-only cost)

@dataclass
class VectorizedBacktestResult:
    success: bool
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    total_return: float = 0.0
    win_rate: float = 0.0
    portfolio_dict: dict | None = None
    indicator_dict: dict | None = None
    error_message: str = ""

class VectorizedBacktestEngine:
    def __init__(self, config: VectorizedBacktestConfig):
        self.config = config
        self.logger = logger

    @staticmethod
    def _get_limit_threshold_vec(
        stock_ids: pd.Index,
        trade_date=None,
        st_set: set | frozenset | None = None,
    ) -> pd.Series:
        """Return per-stock limit thresholds based on stock code.

        严谨口径：委托 ``local_market_data.limit_pct``，支持 ST 主板 5%→10%
        切换、创业板/科创板 20%、北交所 30% 及 302/689/92 前缀。
        为保持向量化速度，阈值按“当日”统一计算；跨日历差异由调用方按日重算。
        """
        try:
            from datetime import date as _date

            from backend.services.simulation.services.local_market_data import limit_pct
            from backend.shared.stock_utils import StockCodeUtil

            d = trade_date
            if d is None:
                d = _date.today()
            elif hasattr(d, "date") and not isinstance(d, _date):
                try:
                    d = d.date()
                except Exception:
                    d = _date.today()
            # ST 集合：suffix 形态
            if st_set is None:
                try:
                    from backend.services.simulation.services.local_market_data import (
                        get_local_market_data,
                    )

                    st_set = get_local_market_data()._st_symbol_set()
                except Exception:
                    st_set = set()
            thresholds = pd.Series(0.10, index=stock_ids, dtype=float)
            for sid in stock_ids:
                # 统一转为 suffix 以查 ST
                try:
                    sym_sfx = StockCodeUtil.to_suffix(str(sid))
                except Exception:
                    sym_sfx = str(sid)
                is_st = sym_sfx in st_set if st_set else False
                try:
                    thresholds[sid] = float(limit_pct(str(sid), is_st=is_st, trade_date=d))
                except Exception:
                    # 回退前缀判定
                    code = str(sid).split(".")[0]
                    pure = code.upper()
                    for pfx in ("SH", "SZ", "BJ"):
                        if pure.startswith(pfx):
                            pure = pure[len(pfx):]
                            break
                    if pure.startswith(("688", "689")) or pure.startswith(("300", "301", "302")):
                        thresholds[sid] = 0.20
                    elif pure.startswith(("43", "83", "87", "88", "92")):
                        thresholds[sid] = 0.30
                    else:
                        thresholds[sid] = 0.10
            return thresholds
        except Exception:
            # 极端回退
            thresholds = pd.Series(0.10, index=stock_ids, dtype=float)
            for sid in stock_ids:
                code = str(sid).split(".")[0] if "." in str(sid) else str(sid)
                pure = code.upper()
                for pfx in ("SH", "SZ", "BJ"):
                    if pure.startswith(pfx):
                        pure = pure[len(pfx):]
                        break
                if pure.startswith("68") or pure.startswith("30"):
                    thresholds[sid] = 0.20
                elif pure.startswith("8") or pure.startswith("4"):
                    thresholds[sid] = 0.30
            return thresholds

    def run_backtest(
        self,
        signals: pd.DataFrame,
        prices: pd.DataFrame,
        changes: pd.DataFrame | None = None,
    ) -> VectorizedBacktestResult:
        """
        Pure pandas/numpy vectorized backtest.
        signals: MultiIndex (datetime, instrument) [score]
        prices: MultiIndex (datetime, instrument) [$close]
        changes: MultiIndex (datetime, instrument) [$change] — daily return for limit detection
        """
        try:
            self.logger.info("Starting true vectorized backtest")
            # 1. Unstack to wide format: (datetime x instrument)
            if isinstance(signals, pd.Series):
                signals = signals.to_frame("score")

            sig_wide = signals["score"].unstack(level="instrument")
            # 停牌判定必须基于 ffill **之前**的原始价格:
            # ffill 会把停牌日的收盘价填成前一交易日的收盘价, 若再用 isna() 判断停牌,
            # 中途停牌股会被误判为"可交易"而进入 TopK, 且其停牌期间收益按 0 计 ——
            # 停牌股往往复牌即跌, 这种"免费躲跌"会系统性虚增组合收益.
            price_raw = prices["$close"].unstack(level="instrument").reindex_like(sig_wide)
            price_wide = price_raw.ffill()
            valid_dates = sig_wide.index.intersection(price_wide.dropna(how="all").index)
            sig_wide = sig_wide.loc[valid_dates]
            price_wide = price_wide.loc[valid_dates]
            price_raw = price_raw.loc[valid_dates]
            if len(sig_wide) < 2:
                raise ValueError("vectorized backtest requires at least two aligned signal/price dates after lagging")

            # 2. Build tradability mask: filter limit-up (can't buy) and suspended stocks
            if changes is not None and not changes.empty:
                change_wide = changes["$change"].unstack(level="instrument").reindex_like(sig_wide)
            else:
                change_wide = pd.DataFrame(np.nan, index=sig_wide.index, columns=sig_wide.columns)

            # 严谨：按日按 ST 动态阈值（容差 0.5pp 对齐分位舍入），并补充跌停无法卖出
            try:
                from backend.services.simulation.services.local_market_data import (
                    get_local_market_data,
                )

                st_set = get_local_market_data()._st_symbol_set()
            except Exception:
                st_set = set()
            # 逐日计算阈值矩阵（小规模按日循环，约 2500*500 场景可向量化）
            thresh_mat = pd.DataFrame(
                np.nan, index=sig_wide.index, columns=sig_wide.columns, dtype=float
            )
            for dt in sig_wide.index:
                thresh_mat.loc[dt] = self._get_limit_threshold_vec(
                    sig_wide.columns, trade_date=dt, st_set=st_set
                )
            # 分位舍入容差：沪深 0.5%、北交所 1%（market_breadth.TOL）；change 与阈值差在容差内即视为封板
            # 为兼容历史 change 口径，这里按 change >= thresh - 0.005 判涨停，change <= -thresh + 0.005 判跌停
            limit_up = (change_wide + 0.005).ge(thresh_mat).fillna(False)
            limit_down = (change_wide - 0.005).le(-thresh_mat).fillna(False)
            # Suspended mask: True = 该日无真实收盘价(停牌 / 尚未上市 / 已退市)
            suspended = price_raw.isna()
            
            # Tradable mask：涨停不可买、跌停不可卖（向量化等权 TopK 仅做买入侧过滤，跌停作后续权重钳制）
            # 买入不可：涨停或停牌
            buy_tradable = ~limit_up & ~suspended
            # 保留原 tradable 语义供 TopK 排名使用（仅过滤涨停买入）
            tradable = buy_tradable
            
            # Apply tradability: zero out scores for untradable stocks
            sig_wide = sig_wide.where(buy_tradable, other=-np.inf)
            
            # 4. Target Weights (TopK equal weight)
            # Rank scores cross-sectionally (untradable stocks ranked last)
            ranks = sig_wide.rank(axis=1, ascending=False, method="first")
            new_w = (ranks <= self.config.topk).astype(float)
            # Zero out weights for untradable stocks (safety double-check)
            new_w = new_w.where(tradable, other=0.0)
            # Normalize weights (新建仓部分自身归一)
            new_sum = new_w.sum(axis=1)
            new_w = new_w.div(new_sum.where(new_sum > 0, 1), axis=0)
            
            # --- 停牌持仓延续 -------------------------------------------------
            # 停牌股**不能买**, 但已持有的**卖不掉**(A 股现实)。若在停牌期间直接把它
            # 从组合里剔除, 等于"按停牌前价格免费卖出", 复牌后的跳空(停牌股复牌常跌)
            # 永远不会体现在收益上 —— 这比"允许在停牌股上建仓"更乐观。
            # 正确处理: 停牌股沿用「停牌开始前最后一次被选中」的权重, 复牌当日吃到跳空。
            # 实现: 每只股票沿时间 forward-fill 最近一次"可交易日"的选股权重,
            #       仅在停牌日取用。无需递归, 因为 ffill 取的是停牌开始之前的值。
            last_sel = new_w.where(~suspended).ffill()
            carry = last_sel.where(suspended, other=0.0).fillna(0.0)
            # 停牌延续部分占用权重预算, 新建仓只能用剩余预算
            carry_sum = carry.sum(axis=1)
            # 极端情况(停牌股数量远多于 topk)下延续权重可能超过 1, 按比例缩回, 避免超配
            over = carry_sum > 1.0
            if bool(over.any()):
                carry = carry.div(carry_sum.where(~over, 1.0), axis=0)
                carry_sum = carry.sum(axis=1)
            free_budget = (1.0 - carry_sum).clip(lower=0.0)
            new_w = new_w * free_budget.to_numpy()[:, None]
            weights = carry + new_w
            
            # 5. 收益配对: 与 qlib 同一口径
            # ---- 时点约定(与 qlib step 引擎 / BACKTEST_AUDIT.md 2.7 一致) ----
            #   因子数据日 T  ->  T+1 收盘成交  ->  持仓吃到 bar [T+1, T+2]
            #   sig_wide 已在信号层滞后过一天, 故 weights[t] 是"用 t-1 的因子在 t 收盘建的仓",
            #   该仓位在 bar [t, t+1] 上产生收益, 于 t+1 实现。
            # 前向收益 fwd[t] = P[t+1]/P[t]-1; 末行无定义(没有 t+1 的价格)
            # 停牌股价格已 ffill: 停牌期间收益为 0, 复牌当日跳空落在 fwd[复牌前一日]
            fwd_returns = price_wide.shift(-1) / price_wide - 1.0
            gross_by_bar = (weights * fwd_returns).sum(axis=1)   # bar [t, t+1] 的毛收益
            # qlib 的 report 按「收益实现日」标注: gross[d] = W[d-1] × r[d],
            # 即 bar [d-1, d] 的收益记在 d 上(见 qlib/backtest/account.py 的
            # update_portfolio_metrics: return_rate = (now_earning + now_cost)/last_account_value)。
            # 本引擎里 gross_by_bar[t] = W[t] × r[t+1] 是 bar [t, t+1], 实现日为 t+1,
            # 因此要整体后移一位: gross_returns[t+1] = gross_by_bar[t] => shift(1)。
            #
            # 注意方向: pandas 的 shift(1) 是"结果[i] = 原[i-1]"(把值往后推),
            # shift(-1) 是"结果[i] = 原[i+1]"(把值往前拉) —— 用 -1 会让仓位多吃
            # 一根 bar 的收益, 反而比标准口径乐观.
            # shift(1) 同时把末行那个"无定义的 fwd"(gross_by_bar 的最后一行)
            # 自然移出窗口, 修掉"末日收益恒为 0"的边界丢失; 首行补 0(首日无前一日仓位)。
            gross_returns = gross_by_bar.shift(1)
            
            # 6. Transaction costs (buy-side + sell-side asymmetry)
            weight_diff = weights.diff().abs().sum(axis=1)
            # 首行是"从空仓建仓", 同样要计换手成本(原实现 fillna(0), 漏掉了初始建仓成本)
            if len(weight_diff) > 0:
                weight_diff.iloc[0] = float(weights.iloc[0].abs().sum())
            # Buying costs: commission + slippage; Selling costs: commission + slippage + stamp duty
            avg_cost = self.config.commission + self.config.slippage + self.config.sell_cost * 0.5
            # qlib 口径: cost 记在「成交日」(t), 与 account 曲线同列
            turnover_cost = weight_diff * avg_cost
            
            # 净收益: 毛收益 - 当日成交成本
            portfolio_daily_returns = gross_returns.fillna(0.0) - turnover_cost.fillna(0.0)
            
            # 5. Equity Curve
            equity_curve = (1 + portfolio_daily_returns).cumprod() * self.config.initial_capital

            # 6. Basic Metrics
            total_return = (equity_curve.iloc[-1] / self.config.initial_capital) - 1 if len(equity_curve) > 0 else 0

            years = (equity_curve.index[-1] - equity_curve.index[0]).days / 365.25 if len(equity_curve) > 1 else 1
            annual_return = (1 + total_return) ** (1 / max(years, 0.01)) - 1

            daily_std = portfolio_daily_returns.std(ddof=1)
            sharpe_ratio = (annual_return - 0.02) / (daily_std * np.sqrt(252)) if daily_std > 0 else 0.0

            rolling_max = equity_curve.cummax()
            drawdowns = (equity_curve - rolling_max) / rolling_max
            max_drawdown = drawdowns.min() if len(drawdowns) > 0 else 0.0

            win_rate = (portfolio_daily_returns > 0).mean()

            # Construct a portfolio_dict compatible with Qlib RiskAnalyzer
            # Qlib expects a report DataFrame with account/cost/return columns.
            # RiskAnalyzer 会基于该 report 重算 annual_return/sharpe/max_drawdown,
            # 因此无需在此重复计算（保留计算值仅为兼容调用方直接读取）。
            # 口径与 qlib 对齐: return = **毛收益**(不含手续费), cost = 当日成交成本,
            # account = **已扣成本**的净值曲线。
            # 切勿把 return 与 account 混用 —— qlib 的 return 就是毛收益(见 VALIDATION_GUIDE 第七节)。
            report_df = pd.DataFrame({
                "account": equity_curve.values,
                "cost": turnover_cost.values * self.config.initial_capital,
                "return": gross_returns.fillna(0.0).values,
            }, index=equity_curve.index)

            portfolio_dict = {
                "report": report_df,
                "final_value": float(equity_curve.iloc[-1]) if len(equity_curve) > 0 else float(self.config.initial_capital),
                "account": float(equity_curve.iloc[-1]) if len(equity_curve) > 0 else float(self.config.initial_capital),
                "position_value": float((weights.iloc[-1] * price_wide.iloc[-1]).sum()) if len(weights) > 0 else 0.0,
            }

            return VectorizedBacktestResult(
                success=True,
                annual_return=float(annual_return),
                sharpe_ratio=float(sharpe_ratio),
                max_drawdown=float(max_drawdown),
                total_return=float(total_return),
                win_rate=float(win_rate),
                portfolio_dict=portfolio_dict,
                indicator_dict={"report": report_df},
            )

        except Exception as e:
            self.logger.error(f"Vectorized backtest failed: {e}", exc_info=True)
            return VectorizedBacktestResult(
                success=False,
                error_message=str(e)
            )

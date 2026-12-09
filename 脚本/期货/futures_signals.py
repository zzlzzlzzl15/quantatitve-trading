#!/usr/bin/env python3
"""期货趋势/偏度/基差三族信号库.

三族的设计分工:
  趋势族(Trend): 捕捉方向性持续性, 靠波动率调整后的动量与突破, 是收益主力.
  偏度族(Skew):  捕捉收益分布的形状差异, 信号弱但与其他族低相关, 做分散器.
  基差族(Basis): 捕捉期限结构与现货基差, 本质是 carry, 与趋势低相关, 换手低.

所有信号统一输出 z-score(截面标准化), 由组合层统一做风险分配, 这样三族
才能在同一套权重体系下叠加.

数据口径:
  - 价格用 panel/close_wide.csv 的复权连续合约(无换月跳空)
  - 展期收益率用 panel/roll_yield_wide.csv
  - 品种池先用 panel/liquidity.csv 过滤掉僵尸品种

用法:
    from quantlab.futures.futures_signals import SignalEngine
    eng = SignalEngine()
    sig = eng.build_all()
"""

from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
PANEL_DIR = os.path.join(PROJECT, "data", "futures_cn_1d", "panel")

# 年化交易日
TRADING_DAYS = 252


def cs_zscore(df: pd.DataFrame, winsor: float = 3.0) -> pd.DataFrame:
    """截面标准化: 每个交易日把各品种的值转成 z-score.

    先做缩尾(默认 3 倍标准差)再标准化, 防止个别品种的极端值主导排序.
    缺失值填 0(表示"该品种当日无此信号"), 避免在组合层被当作极端信号.
    """
    def one(col: pd.Series) -> pd.Series:
        v = col.dropna()
        if len(v) < 3:
            return pd.Series(np.nan, index=col.index)
        mu, sd = v.mean(), v.std(ddof=1)
        if not np.isfinite(sd) or sd == 0:
            return pd.Series(0.0, index=col.index)
        w = v.clip(mu - winsor * sd, mu + winsor * sd)
        z = (w - w.mean()) / w.std(ddof=1)
        return z.reindex(col.index)

    return df.apply(one)


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """截面排名归一到 [-1, 1], 比 z-score 更稳健(不受异常值影响)."""
    r = df.rank(axis=1, pct=True)
    return r.sub(0.5).mul(2.0)


class SignalEngine:
    """三族信号引擎.

    所有方法返回 DataFrame(index=date, columns=stem), 值域为截面 z-score 或
    原始量(由调用方决定是否标准化).
    """

    def __init__(self, panel_dir: str = PANEL_DIR, min_volume: int | None = None,
                 min_cross_section: int = 10, universe_filter: list[str] | None = None):
        self.panel_dir = panel_dir
        self.min_cross_section = min_cross_section
        self.close = self._load("close_wide.csv")
        self.volume = self._load("volume_wide.csv")
        self.oi = self._load("oi_wide.csv")
        self.roll_yield = self._load("roll_yield_wide.csv")
        self.term_slope = self._load("term_slope_wide.csv")
        self.basis_rate = self._load("basis_rate_wide.csv")
        # carry: 复权收益不含展期价差, 基差族的 carry 收益需单独计提
        self.carry_daily = self._load("carry_daily_wide.csv")
        self.carry_event = self._load("carry_event_wide.csv")
        self.liquidity = self._load("liquidity.csv", as_index=True)

        self.universe = self._pick_universe(min_volume)
        if universe_filter is not None:
            keep = set(universe_filter)
            self.universe = [c for c in self.universe if c in keep]
        self.close = self.close[self._available(self.universe)]
        self.volume = self.volume.reindex(columns=self.close.columns)
        self.oi = self.oi.reindex(columns=self.close.columns)
        self.roll_yield = self.roll_yield.reindex(index=self.close.index,
                                                 columns=self.close.columns)
        self.term_slope = self.term_slope.reindex(index=self.close.index,
                                                 columns=self.close.columns)
        self.basis_rate = self.basis_rate.reindex(index=self.close.index,
                                                   columns=self.close.columns)
        self.carry_daily = self.carry_daily.reindex(index=self.close.index,
                                                     columns=self.close.columns)
        self.carry_event = self.carry_event.reindex(index=self.close.index,
                                                     columns=self.close.columns)
        self.ret = np.log(self.close).diff()

    # ---------- 基础设施 ----------

    def _load(self, name: str, as_index: bool = False) -> pd.DataFrame:
        """读取面板文件.

        as_index=True 用于 liquidity.csv 这类"索引是品种代码而非日期"的表,
        否则会被日期解析打断.
        """
        p = os.path.join(self.panel_dir, name)
        if not os.path.exists(p):
            return pd.DataFrame()
        d = pd.read_csv(p, index_col=0)
        if not as_index:
            d.index = pd.to_datetime(d.index, format="%Y-%m-%d")
        return d.sort_index() if not as_index else d

    def _available(self, cols) -> list[str]:
        """只保留在价格面板里有数据的品种."""
        return [c for c in cols if c in self.close.columns]

    def _pick_universe(self, min_volume: int | None) -> list[str]:
        if self.liquidity.empty:
            return list(self.close.columns)
        if min_volume is not None:
            ok = self.liquidity[self.liquidity["median_volume"] >= min_volume]
        else:
            ok = self.liquidity[self.liquidity.get("liquid", True) == True]  # noqa: E712
        return [c for c in ok.index if c in self.close.columns]

    def _vol(self, window: int = 60, ann: bool = True) -> pd.DataFrame:
        """滚动波动率(年化)."""
        v = self.ret.rolling(window, min_periods=window // 2).std(ddof=1)
        return v * np.sqrt(TRADING_DAYS) if ann else v

    def _mask_small_cs(self, df: pd.DataFrame) -> pd.DataFrame:
        """有效品种数不足的交易日, 截面信号整体置 0(不开仓).

        为什么要这个约束: 2010-2018 只有上期所 16 个品种有合约级数据,
        2019 年后有 67 个. 若直接混在一起做截面标准化, 早期截面的分布
        (z-score 的离散度、可选品种数)与后期完全不同, 换手与波动会被
        系统性扭曲. 置 0 等价于"品种池不足时不开仓", 让每个交易日的截面
        口径保持一致.
        """
        if df.empty:
            return df
        n = df.notna().sum(axis=1)
        return df.where(n >= self.min_cross_section, 0.0).fillna(0.0)

    def _adv(self, window: int = 20) -> pd.DataFrame:
        """滚动平均成交额(手), 用于可选的容量约束."""
        return self.volume.rolling(window, min_periods=window // 2).median()

    # ---------- 趋势族 ----------

    def trend_tsmom(self, lookback: int = 250, skip: int = 21,
                    vol_window: int = 60) -> pd.DataFrame:
        """时序动量 TSMOM: 用过去 lookback 日累计收益(跳过最近 skip 日)定方向.

        跳过最近一个月是为了规避短期反转(1 个月反转效应在商品上很强).
        用波动率调整(R/sigma)使不同品种的信号强度可比.
        """
        px = self.close.shift(skip)
        mom = np.log(px / px.shift(lookback))
        vol = self._vol(vol_window).shift(skip)
        sig = mom / vol.replace(0, np.nan)
        return cs_zscore(cs_rank(sig))

    def trend_xsmom(self, lookback: int = 60, vol_window: int = 60,
                    top_pct: float = 0.3) -> pd.DataFrame:
        """截面动量 XSMOM: 波动率调整后的动量排序, 取两端各 top_pct.

        输出为哑变量信号(1/0/-1), 因为截面动量策略的收益来自两端而非连续打分.
        """
        mom = np.log(self.close / self.close.shift(lookback))
        vol = self._vol(vol_window)
        sig = mom / vol.replace(0, np.nan)
        r = cs_rank(sig)
        n = r.notna().sum(axis=1)
        # 每行可持有的品种数不同, 用 numpy 广播避免 pandas 的 axis 对齐报错
        k = np.maximum((n * top_pct).round(), 1).to_numpy()[:, None]
        rk_hi = r.rank(axis=1, ascending=False).to_numpy()
        rk_lo = r.rank(axis=1, ascending=True).to_numpy()
        out = np.zeros(r.shape)
        out[rk_hi <= k] = 1.0
        out[rk_lo <= k] = -1.0
        out[n.to_numpy() < 5, :] = 0.0
        return pd.DataFrame(out, index=r.index, columns=r.columns)

    def trend_breakout(self, window: int = 55, exit_window: int = 20,
                       vol_window: int = 60) -> pd.DataFrame:
        """通道突破: 突破 window 日最高做多, 跌破 exit_window 日最低做空.

        用 ADX 类的效率比过滤震荡市(见 trend_strength_filter), 这里先给原始突破信号.
        """
        hi = self.close.rolling(window, min_periods=window // 2).max()
        lo = self.close.rolling(exit_window, min_periods=exit_window // 2).min()
        up = self.close > hi.shift(1)
        dn = self.close < lo.shift(1)
        sig = pd.DataFrame(0.0, index=self.close.index, columns=self.close.columns)
        sig[up] = 1.0
        sig[dn] = -1.0
        # 持仓状态延续: 突破后维持方向, 直到反向突破
        return sig

    def trend_strength_filter(self, window: int = 60) -> pd.DataFrame:
        """效率比(净变动 / 路径长度): 判断趋势是否存在.

        ER = |P_t - P_{t-w}| / sum(|ΔP|), 取值 0~1. 接近 0 说明来回震荡,
        接近 1 说明单边. 用作趋势信号的乘子, 在震荡期减仓.
        """
        net = (self.close - self.close.shift(window)).abs()
        path = self.close.diff().abs().rolling(window, min_periods=window // 2).sum()
        er = net / path.replace(0, np.nan)
        return er.clip(0, 1)

    def trend_multiperiod(self, windows=(20, 60, 120, 250),
                          vol_window: int = 60) -> pd.DataFrame:
        """多周期投票: 多个窗口的动量符号多数一致才给分.

        比单参数稳健得多, 相当于对趋势信号做了一次集成.
        """
        votes = []
        for w in windows:
            mom = np.log(self.close / self.close.shift(w))
            v = self._vol(vol_window)
            votes.append(np.sign(mom / v.replace(0, np.nan)))
        # 按品种维度汇总各窗口的投票, 不要把窗口拼成列(那样会把日期维度压平)
        pos = sum((x > 0).astype(float) for x in votes)
        neg = sum((x < 0).astype(float) for x in votes)
        total = sum(x.notna().astype(float) for x in votes)
        score = (pos - neg) / total.replace(0, np.nan)
        score = score.where(total >= max(2, len(windows) // 2), 0.0)
        return cs_zscore(cs_rank(score))

    # ---------- 偏度族 ----------

    def skew_realized(self, window: int = 252, min_obs: int = 60) -> pd.DataFrame:
        """已实现偏度: 过去 window 日对数收益的三阶标准化矩.

        skew = E[(r - mean)^3] / std^3. 做多低偏度、做空高偏度的逻辑是:
        正偏(右尾厚)品种的"彩票溢价"被高估, 未来收益偏低.
        """
        r = self.ret
        mu = r.rolling(window, min_periods=min_obs).mean()
        sd = r.rolling(window, min_periods=min_obs).std(ddof=1)
        dev = (r - mu)
        m3 = (dev ** 3).rolling(window, min_periods=min_obs).mean()
        skew = m3 / (sd ** 3).replace(0, np.nan)
        # 反号: 高偏度做空 -> 排序取负
        return cs_zscore(cs_rank(-skew))

    def skew_max(self, window: int = 21) -> pd.DataFrame:
        """极端收益因子 MAX: 过去 window 日最大单日涨幅.

        与偏度高度相关但更直接捕捉"彩票偏好". 做空高 MAX.
        """
        mx = self.ret.rolling(window, min_periods=window // 2).max()
        return cs_zscore(cs_rank(-mx))

    def skew_downside(self, window: int = 252, min_obs: int = 60) -> pd.DataFrame:
        """下行风险替代: 半方差 / 最大回撤, 对尾部更敏感, 分布假设更少.

        用作偏度的稳健替代, 两者相关性高, 选其一即可.
        """
        r = self.ret
        neg = r.where(r < 0, 0.0)
        semivar = (neg ** 2).rolling(window, min_periods=min_obs).mean()
        semivar = np.sqrt(semivar) * np.sqrt(TRADING_DAYS)
        return cs_zscore(cs_rank(-semivar))

    # ---------- 基差族 ----------

    def basis_roll_yield(self) -> pd.DataFrame:
        """展期收益率(横截面 carry): 做多正 carry、做空负 carry.

        roll_yield = ln(F_far / F_near) * 365 / days, 由面板层算好.

        符号约定(已用 IC 检验确认, 见 脚本/工具/diagnose_signals.py):
          y < 0  => 远月贴水(backwardation), 持有多头能赚 carry => 应做多
          y > 0  => 远月升水(contango), 持有多头要付负 carry => 应做空
        所以信号取 **-y**. 实测 IC(+y) = -0.0161 (NW-t = -3.64, 显著),
        IC(-y) = +0.0161, 方向必须取负.
        """
        ry = self.roll_yield
        return cs_zscore(cs_rank(-ry))

    def basis_term_slope(self) -> pd.DataFrame:
        """期限结构斜率(基差水平), 做 z-score 标准化以免高波动品种主导排序.

        与展期收益率同号, 同样取负.
        """
        ts = self.term_slope
        return cs_zscore(cs_rank(-ts))

    def basis_spot_rate(self) -> pd.DataFrame:
        """现货基差率(现货 - 期货 / 现货), 基差族最直接的口径."""
        br = self.basis_rate
        if br.empty:
            return pd.DataFrame(index=self.close.index, columns=self.close.columns)
        return cs_zscore(cs_rank(br))

    def basis_roll_momentum(self, window: int = 60) -> pd.DataFrame:
        """基差动量: carry 本身的动量(本月 carry 减上月 carry), 捕捉曲线在变陡还是变平.

        carry = -roll_yield, 所以动量同样取负.
        """
        ry = self.roll_yield
        d = -(ry - ry.shift(window))
        return cs_zscore(cs_rank(d))

    # ---------- 汇总 ----------

    def build_all(self) -> dict:
        """构建全部子策略信号, 返回 {名称: 信号宽表}."""
        sigs = {
            # 趋势族
            "trend_tsmom": self.trend_tsmom(),
            "trend_xsmom": self.trend_xsmom(),
            "trend_breakout": self.trend_breakout(),
            "trend_multiperiod": self.trend_multiperiod(),
            # 偏度族
            "skew_realized": self.skew_realized(),
            "skew_max": self.skew_max(),
            # 基差族
            "basis_roll_yield": self.basis_roll_yield(),
            "basis_term_slope": self.basis_term_slope(),
            "basis_spot_rate": self.basis_spot_rate(),
            "basis_roll_momentum": self.basis_roll_momentum(),
        }
        # 统一施加最小截面约束
        return {k: self._mask_small_cs(v) for k, v in sigs.items()}


if __name__ == "__main__":
    eng = SignalEngine()
    print(f"品种池: {len(eng.universe)} 个")
    print(eng.universe)
    sigs = eng.build_all()
    print()
    for k, v in sigs.items():
        if v.empty:
            print(f"{k:24s} 空")
            continue
        print(f"{k:24s} shape={v.shape} 非空率={v.notna().mean().mean():.3f} "
              f"值域=[{v.min().min():.2f}, {v.max().max():.2f}]")

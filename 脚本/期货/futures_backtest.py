#!/usr/bin/env python3
"""期货组合层回测: 把三族信号组装成可交易的组合, 并诊断"月度稳定性".

设计要点(直接对应"公司月度收益非常稳定"这个目标):

1. 月频调仓(rebalance="M")
   月度收益稳定的第一要件是低换手. 日频调仓下, 哪怕信号有效, 成本与噪声
   也会把月度收益打散; 月频调仓让组合收益几乎完全由"信号在月内的持续性"决定.

2. 信号滞回(hysteresis)
   调仓日只在目标权重与当前权重偏离超过阈值时才动手. 这是把"月度调仓"
   进一步变成"带容忍带的月度调仓", 能把换手再砍掉 30%~50%, 而信号强度
   只损失很小一部分.

3. 波动率倒数加权 + 组合波动率目标
   品种层用 1/sigma 定权重(风险平价), 组合层再整体缩放到目标年化波动.
   这一层不产生 alpha, 但直接决定了月度收益的"厚度"是否均匀: 它避免某个
   高波动品种在某个月份吃掉全部盈亏.

4. 族间风险预算
   三族给独立的风险预算(如趋势 50% / 基差 30% / 偏度 20%), 而不是简单
   等权相加. 因为偏度族信号弱、稳定性差, 给它太大预算会污染整体月度曲线.

5. 成本模型
   手续费按 bp 计(国内商品期货平均 1.5~3 bp 单边), 滑点按 1 个 tick 估算.
   月频调仓下, 年化成本通常只有 1%~3%, 不构成策略生死线.

诊断指标(按项目 VALIDATION_GUIDE.md 口径):
  - 年化收益 / 夏普 / MDD / Calmar
  - 月度胜率、单月最差收益、月度收益标准差(直接衡量"稳定")
  - 连续亏损月数(稳定性的硬指标)
  - 滚动 12 月夏普的最小值(最差的一段历史表现)
  - Newey-West 修正 t 值(月度收益序列, 需按项目既有实现用 numpy 数组)

用法:
    python 脚本/期货/futures_backtest.py
    python 脚本/期货/futures_backtest.py --rebalance M --target-vol 0.10 --freq M
"""

from pathlib import Path
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantlab.futures.futures_signals import SignalEngine  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
OUT_DIR = os.path.join(PROJECT, "reports", "futures")

TRADING_DAYS = 252
MONTHS_PER_YEAR = 12

# 族 -> 子策略清单.
# ALL_SIGNALS 是全部候选; CORE_SIGNALS 是按"分年度 IC 方向一致性 >= 70%"
# 筛选后的稳健子集(见 脚本/工具/diagnose_signals.py 输出).
#
# 筛选结果(正号年份占比):
#   trend_multiperiod  81.3% ✓   basis_roll_yield  78.6% ✓
#   trend_xsmom        75.0% ✓   basis_term_slope  78.6% ✓
#   trend_breakout     68.8% ✗   basis_roll_momentum 61.5% ✗
#   trend_tsmom        46.2% ✗   skew_realized     38.5% ✗
#                                  skew_max          40.0% ✗
#
# 两点必须说明:
# 1. 偏度族两个信号在本样本(中国商品期货)上方向一致性仅 38%/40%, 截面 IC 约为 0,
#    单独回测年化 -6.05%/夏普 -0.78. "彩票溢价反转"是美股个股的结论, 在商品期货
#    上不成立. 因此偏度族不作为 alpha 来源, 预算归零; 如需使用应降级为过滤器.
# 2. basis_roll_yield 与 basis_term_slope 的年度 IC 序列几乎完全一致 —— 期限结构
#    斜率是展期收益率的单调变换, 两者是同一个信号. 基差族实际只有 1 个独立信号,
#    这也解释了为什么它与趋势族相关性低(0.18)却依然有效.
ALL_SIGNALS = {
    "trend": ["trend_tsmom", "trend_xsmom", "trend_breakout", "trend_multiperiod"],
    "skew": ["skew_realized", "skew_max"],
    "basis": ["basis_roll_yield", "basis_term_slope", "basis_roll_momentum"],
}

CORE_SIGNALS = {
    "trend": ["trend_xsmom", "trend_multiperiod"],
    "skew": [],
    "basis": ["basis_roll_yield"],
}

FAMILY_MEMBERS = CORE_SIGNALS

# 各族默认风险预算(组合总波动率的分配比例)
# 依据: 脚本/期货/futures_config_scan.py 的 IS/OOS 分离扫描(108 个配置).
# 偏度族在本样本上截面 IC ≈ 0 且拖累组合, 故预算归零;
# 趋势与基差族等权, 两族 IS/OOS 夏普排名相关 Spearman = +0.975.
DEFAULT_BUDGET = {"trend": 0.50, "basis": 0.50, "skew": 0.0}


def parse_budget(spec: str) -> dict:
    """把 "trend=0.5,basis=0.5,skew=0" 解析成预算字典."""
    out = {}
    for part in spec.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=")
        out[k.strip().lower()] = float(v)
    return out


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 工具


def nw_t(series: pd.Series, lags: int = 12) -> float:
    """Newey-West 修正 t 值.

    重要: 滞后乘积必须用 numpy 数组做. 用 pandas Series 会因 index 对齐退化成
    自身平方, 把 t 值从 6.5 压到 1.5 —— 这是项目里踩过的坑
    (脚本/工具/analyze_periods.py 的 _nw_t).
    """
    x = np.asarray(series.dropna().to_numpy(), dtype="float64")
    n = len(x)
    if n < 20:
        return float("nan")
    e = x - x.mean()
    gamma0 = float(e @ e) / n
    var = gamma0
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        cov = float(e[k:] @ e[:-k]) / n
        var += 2.0 * w * cov
    if var <= 0:
        return float("nan")
    return float(x.mean() / (np.sqrt(var / n)))


def pick_rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """标记调仓日. 用"每期最后一个交易日"而非自然月末, 避免月末非交易日落空."""
    if freq.upper() == "D":
        return pd.Series(True, index=index)
    key = index.to_period("M" if freq.upper() == "M" else "W")
    last = pd.Series(index, index=index).groupby(key).transform("max")
    return pd.Series(index == last, index=index)


def smooth_weights(w: pd.DataFrame, halflife: float) -> pd.DataFrame:
    """对目标权重做时间平滑(EWMA), 抑制信号抖动带来的无谓换手.

    halflife 以交易日计; halflife<=0 表示不平滑.
    """
    if halflife <= 0:
        return w
    alpha = 1.0 - 0.5 ** (1.0 / halflife)
    return w.ewm(alpha=alpha, adjust=False).mean()


def apply_hysteresis(target: pd.DataFrame, held: pd.DataFrame,
                     band: float) -> pd.DataFrame:
    """滞回带: 目标权重与当前持仓偏离小于 band 的部分不动.

    只在调仓日生效(其余日期 target 已是持仓), 避免连续两日反复微调.
    """
    diff = target - held
    adj = target.copy()
    small = diff.abs() < band
    adj[small] = held[small]
    return adj


# ---------------------------------------------------------------- 组合层


class Portfolio:
    """信号 -> 权重 -> 收益 的完整链路.

    权重生成顺序(顺序很重要):
      1. 族内: 多个子策略等权合成, 截面标准化后 demean
      2. 族间: 按风险预算加权求和
      3. 品种层: 波动率倒数定权重(风险平价)
      4. 组合层: 整体缩放到目标年化波动
      5. 调仓日: 滞回带过滤 + 换手成本
    """

    def __init__(self, engine: SignalEngine, target_vol: float = 0.10,
                 vol_window: int = 60, rebalance: str = "M",
                 hysteresis: float = 0.005, smooth_halflife: float = 10.0,
                 family_budget: dict | None = None,
                 long_only: bool = False, cost_bps: float = 3.0,
                 exec_lag: int = 2):
        self.eng = engine
        self.target_vol = target_vol
        self.vol_window = vol_window
        self.rebalance = rebalance
        self.hysteresis = hysteresis
        self.smooth_halflife = smooth_halflife
        self.budget = family_budget or DEFAULT_BUDGET
        self.long_only = long_only
        self.cost_bps = cost_bps
        # exec_lag: 因子算出的目标权重滞后多少根 bar 才开始吃收益
        #   1 = 同 bar 成交(因子算出当天就按当天收盘价成交) —— 乐观, 不可实现
        #   2 = 下一 bar 成交(T 算因子 -> T+1 收盘交易 -> 吃 [T+1, T+2]) —— 与 qlib 股票口径一致
        self.exec_lag = int(exec_lag)

    # --- 步骤 1-2: 族内合成 + 族间预算 ---

    def family_composites(self, sigs: dict) -> dict:
        """每个族内部把多个子策略等权合成, 得到 (date, stem) 的族信号.

        族内等权而非加权: 子策略之间强弱很难在样本外稳定判断, 等权更稳健.
        """
        out = {}
        for fam, members in FAMILY_MEMBERS.items():
            mats = []
            for m in members:
                if m not in sigs:
                    continue
                d = sigs[m]
                if d.empty or d.notna().mean().mean() < 0.05:
                    continue
                mats.append(d.reindex_like(self.eng.close).fillna(0.0))
            if not mats:
                continue
            comp = sum(mats) / len(mats)
            # 去均值: 多空对称, 避免整体漂移
            comp = comp.sub(comp.mean(axis=1), axis=0)
            out[fam] = comp
        return out

    def build_signal(self, sigs: dict) -> pd.DataFrame:
        """三族按风险预算加权 -> 总信号."""
        fam = self.family_composites(sigs)
        total = None
        for f, s in fam.items():
            b = self.budget.get(f, 0.0)
            if b == 0:
                continue
            contrib = s * b
            total = contrib if total is None else total + contrib
        if total is None:
            raise SystemExit("没有可用信号")
        total = total.fillna(0.0)
        if self.long_only:
            total = total.clip(lower=0.0)
        return total

    # --- 步骤 3-4: 风险平价 + 波动率目标 ---

    def vol_scale(self) -> pd.DataFrame:
        """每个品种的 1/波动率 权重(风险平价)."""
        vol = self.eng._vol(self.vol_window)
        inv = 1.0 / vol.replace(0, np.nan)
        return inv

    def to_weights(self, signal: pd.DataFrame) -> pd.DataFrame:
        """信号 -> 目标权重(毛敞口 = 1).

        做法:
          raw = signal * inv_vol        信号强度 × 风险平价缩放
          w = raw / sum(|raw|)           归一到总毛敞口 1
          再按组合实现波动缩放到 target_vol
        """
        inv = self.vol_scale().reindex_like(signal)
        raw = signal * inv
        denom = raw.abs().sum(axis=1).replace(0, np.nan)
        w = raw.div(denom, axis=0).fillna(0.0)

        # 组合层波动率目标: 用近 60 日已实现波动估计当前组合波动
        port_r = (w.shift(1).fillna(0.0) * self.eng.ret.fillna(0.0)).sum(axis=1)
        realized = port_r.rolling(60, min_periods=20).std(ddof=1) * np.sqrt(TRADING_DAYS)
        scale = (self.target_vol / realized.replace(0, np.nan)).clip(
            upper=3.0).fillna(1.0)
        w = w.mul(scale, axis=0)
        return w

    # --- 步骤 5: 调仓 + 成本 ---

    def run(self, sigs: dict) -> dict:
        signal = self.build_signal(sigs)
        target = self.to_weights(signal)

        idx = self.eng.close.index
        target = target.reindex(idx).fillna(0.0)

        # 只在调仓日更新目标, 其余日沿用上一次的持仓
        reb = pick_rebalance_dates(idx, self.rebalance)
        target = target.where(reb, other=np.nan)
        target = target.ffill().fillna(0.0)

        # 平滑(抑制信号抖动) + 滞回(抑制微小偏离)
        target = smooth_weights(target, self.smooth_halflife)
        # 参考持仓: 上一决策日的目标权重(用于滞回与换手)
        ref_held = target.shift(1).fillna(0.0)
        target = apply_hysteresis(target, ref_held, self.hysteresis)

        # 换手与成本
        turnover = (target - ref_held).abs().sum(axis=1)
        # 交易在决策日之后的第 (exec_lag-1) 根 bar 收盘执行, 成本记在成交日(与 qlib 口径一致)
        cost = turnover.shift(self.exec_lag - 1).fillna(0.0) * self.cost_bps / 1e4
        
        # 组合收益: 持仓权重按 exec_lag 口径
        #   exec_lag=2 (默认): target[t] 由 close[t] 算出 -> t+1 收盘执行 -> 持仓吃 ret[t+1]
        #                     (bar [t+1, t+2]), 与 qlib 股票口径完全一致
        #   exec_lag=1: 同 bar 成交, 吃 bar [t, t+1] —— 比 qlib 乐观一根 bar
        # ret[t] 是 bar [t-1, t] 的收益, 其持仓 = target[t-exec_lag]
        ret = self.eng.ret.reindex(idx).fillna(0.0)
        held = target.shift(self.exec_lag).fillna(0.0)
        spot = (held * ret).sum(axis=1)

        # carry 收益: 复权收益不含展期价差, 必须单独计提.
        # carry = -roll_yield/252, 多头持 backwardation 品种为正, 空头反之.
        if not self.eng.carry_daily.empty:
            cd = self.eng.carry_daily.reindex(idx).fillna(0.0)
            carry = (held * cd).sum(axis=1)
        else:
            carry = pd.Series(0.0, index=idx)

        gross = spot + carry
        net = gross - cost

        return {
            "weights": target,
            "held_weights": held,
            "spot": spot,
            "carry": carry,
            "gross": gross,
            "net": net,
            "turnover": turnover,
            "cost": cost,
            "signal": signal,
        }


# ---------------------------------------------------------------- 评估


def evaluate(net: pd.Series, gross: pd.Series, turnover: pd.Series,
             label: str = "组合") -> dict:
    """生成月度稳定性诊断表."""
    r = net.dropna()
    if len(r) < 60:
        return {"label": label}

    ann_ret = (1.0 + r).prod() ** (TRADING_DAYS / len(r)) - 1.0
    ann_vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum = (1.0 + r).cumprod()
    dd = cum / cum.cummax() - 1.0
    mdd = dd.min()

    # 月度聚合
    m = r.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()
    if len(m) < 6:
        return {"label": label}

    worst_month = m.min()
    best_month = m.max()
    m_std = m.std(ddof=1)
    # 月度胜率: 正收益月份占比
    m_win = (m > 0).mean()
    # 连续亏损月(连续为负的月份)
    neg = (m < 0).astype(int)
    run = 0
    max_run = 0
    for v in neg:
        run = run + 1 if v else 0
        max_run = max(max_run, run)
    # 月度收益的"下行半标准差"占比
    downside = m[m < 0]
    down_ratio = downside.std(ddof=1) / m_std if len(downside) > 2 and m_std > 0 else np.nan

    # 滚动 12 月夏普
    roll_m = m.rolling(12).apply(lambda x: x.mean() / x.std(ddof=1) * np.sqrt(12),
                                 raw=False).dropna()
    roll_min = roll_m.min() if len(roll_m) else np.nan

    return {
        "label": label,
        "months": len(m),
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": ann_ret / abs(mdd) if mdd < 0 else np.nan,
        "month_win": m_win,
        "month_std": m_std,
        "worst_month": worst_month,
        "best_month": best_month,
        "max_loss_streak": max_run,
        "downside_ratio": down_ratio,
        "roll12_sharpe_min": roll_min,
        "month_nw_t": nw_t(m, lags=6),
        "ann_turnover": turnover.mean() * TRADING_DAYS,
        "ann_cost": (gross - net).mean() * TRADING_DAYS,
    }


def fmt_table(rows: list[dict]) -> str:
    if not rows:
        return "(无数据)"
    cols = [
        ("label", "策略", "{:<22}"),
        ("ann_ret", "年化", "{:>8.2%}"),
        ("ann_vol", "年化波动", "{:>8.2%}"),
        ("sharpe", "夏普", "{:>8.2f}"),
        ("mdd", "最大回撤", "{:>9.2%}"),
        ("month_win", "月胜率", "{:>8.1%}"),
        ("month_std", "月度std", "{:>8.2%}"),
        ("worst_month", "最差月", "{:>9.2%}"),
        ("max_loss_streak", "连亏月", "{:>6.0f}"),
        ("roll12_sharpe_min", "滚动夏普min", "{:>12.2f}"),
        ("ann_turnover", "年换手", "{:>7.2f}"),
        ("ann_cost", "年成本", "{:>8.2%}"),
    ]
    head = f"{'策略':<22}" + " ".join(
        f"{c[1]:>{max(0, len(c[2]) - 2)}}" for c in cols[1:]
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        parts = []
        for key, _, fmt in cols:
            v = r.get(key)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                parts.append(f"{'--':>{len(fmt) - 2}}")
            elif key == "label":
                parts.append(f"{str(v):<22}")
            elif "max_loss_streak" == key:
                parts.append(f"{int(v):>6}")
            else:
                parts.append(fmt.format(v))
        lines.append(" ".join(parts))
    return "\n".join(lines)


def monthly_table(net: pd.Series, name: str) -> pd.DataFrame:
    m = net.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0).dropna()
    out = pd.DataFrame({
        "月收益": m,
        "累计": (1.0 + m).cumprod() - 1.0,
    })
    out.index.name = "月份"
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="期货三族组合层回测与月度稳定性诊断")
    p.add_argument("--rebalance", default="M", choices=["D", "W", "M"])
    p.add_argument("--target-vol", type=float, default=0.10)
    p.add_argument("--vol-window", type=int, default=60)
    p.add_argument("--hysteresis", type=float, default=0.005)
    p.add_argument("--smooth-halflife", type=float, default=10.0)
    p.add_argument("--cost-bps", type=float, default=3.0)
    p.add_argument("--long-only", action="store_true")
    p.add_argument("--budget", default="",
                   help="族预算, 如 trend=0.5,basis=0.5,skew=0")
    p.add_argument("--universe", default="all",
                   help="品种池: all 或逗号分隔的品种代码")
    p.add_argument("--start", default="", help="回测起始日 YYYYMMDD")
    p.add_argument("--end", default="", help="回测结束日 YYYYMMDD")
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--exec-lag", type=int, default=2, choices=[1, 2],
                   help="目标权重滞后几根 bar 才开始吃收益: "
                        "1=同 bar 成交(乐观, 不可实现); 2=下一 bar 成交(与 qlib 股票口径一致)")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    uni = None
    if args.universe and args.universe.lower() != "all":
        uni = [x.strip().upper() for x in args.universe.split(",") if x.strip()]

    eng = SignalEngine(universe_filter=uni)
    budget = parse_budget(args.budget) if args.budget else None
    if budget:
        log(f"族预算: {budget}")
    # 区间过滤: 统一作用在价格面板上, 避免信号与收益的日期范围不一致
    if args.start:
        eng.close = eng.close.loc[eng.close.index >= pd.Timestamp(args.start)]
    if args.end:
        eng.close = eng.close.loc[eng.close.index <= pd.Timestamp(args.end)]
    eng.ret = np.log(eng.close).diff()
    eng.volume = eng.volume.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.roll_yield = eng.roll_yield.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.term_slope = eng.term_slope.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.basis_rate = eng.basis_rate.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.carry_daily = eng.carry_daily.reindex(index=eng.close.index, columns=eng.close.columns)
    eng.carry_event = eng.carry_event.reindex(index=eng.close.index, columns=eng.close.columns)

    log(f"品种池: {len(eng.universe)} 个; 面板 {eng.close.shape[0]} 个交易日 "
        f"({eng.close.index.min().date()} ~ {eng.close.index.max().date()})")

    sigs = eng.build_all()
    log(f"信号数: {len(sigs)}")

    rows = []
    results = {}

    # --- 单族回测: 看每一族单独的稳定性 ---
    for fam, members in FAMILY_MEMBERS.items():
        sub = {m: sigs[m] for m in members if m in sigs}
        pf = Portfolio(eng, target_vol=args.target_vol, vol_window=args.vol_window,
                       rebalance=args.rebalance, hysteresis=args.hysteresis,
                       smooth_halflife=args.smooth_halflife,
                       family_budget={fam: 1.0}, long_only=args.long_only,
                       cost_bps=args.cost_bps, exec_lag=args.exec_lag)
        try:
            r = pf.run(sub)
        except SystemExit as e:
            log(f"  [{fam}] 跳过: {e}")
            continue
        rows.append(evaluate(r["net"], r["gross"], r["turnover"], f"{fam} 族"))
        results[fam] = r

    # --- 三族合成 ---
    pf = Portfolio(eng, target_vol=args.target_vol, vol_window=args.vol_window,
                   rebalance=args.rebalance, hysteresis=args.hysteresis,
                   smooth_halflife=args.smooth_halflife, long_only=args.long_only,
                   family_budget=budget, cost_bps=args.cost_bps,
                   exec_lag=args.exec_lag)
    res = pf.run(sigs)
    rows.append(evaluate(res["net"], res["gross"], res["turnover"], "核心组合"))
    results["all"] = res

    log("")
    log("=" * 120)
    log(f"调仓频率={args.rebalance}  目标波动={args.target_vol:.0%}  "
        f"滞回带={args.hysteresis:.2%}  平滑hl={args.smooth_halflife}  "
        f"成本={args.cost_bps:.1f}bp")
    log("=" * 120)
    log(fmt_table(rows))

    # --- 频率敏感性: 月度稳定性对调仓频率有多敏感 ---
    log("")
    log("调仓频率敏感性:")
    sens = []
    for freq in ["D", "W", "M"]:
        p2 = Portfolio(eng, target_vol=args.target_vol, vol_window=args.vol_window,
                       rebalance=freq, hysteresis=args.hysteresis,
                       smooth_halflife=args.smooth_halflife, long_only=args.long_only,
                       cost_bps=args.cost_bps, exec_lag=args.exec_lag)
        r2 = p2.run(sigs)
        e = evaluate(r2["net"], r2["gross"], r2["turnover"], freq)
        sens.append(e)
    log(fmt_table(sens))

    # --- 族间相关性: 稳定性来自低相关 ---
    log("")
    log("族间日收益相关性(组合总毛敞口归一后的日收益):")
    fam_ret = {}
    for fam, r in results.items():
        if fam == "all":
            continue
        w = r["held_weights"]
        ret = eng.ret.reindex(w.index).fillna(0.0)
        fam_ret[fam] = (w * ret).sum(axis=1)
    if len(fam_ret) > 1:
        cr = pd.DataFrame(fam_ret).corr()
        log(cr.to_string())

    # --- 保存 ---
    r_all = results["all"]
    pd.DataFrame(r_all["net"]).to_csv(
        os.path.join(args.out, "portfolio_net.csv"), encoding="utf-8-sig")
    monthly_table(r_all["net"], "all").to_csv(
        os.path.join(args.out, "monthly_returns.csv"), encoding="utf-8-sig")
    r_all["weights"].to_csv(
        os.path.join(args.out, "target_weights.csv"), encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(
        os.path.join(args.out, "summary.csv"), index=False, encoding="utf-8-sig")

    log("")
    log(f"输出 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

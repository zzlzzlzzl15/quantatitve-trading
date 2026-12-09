#!/usr/bin/env python3
"""期货**成交量信号族** —— 用户要求引入成交量维度。

## 现状与问题

当前 `脚本/期货/futures_signals.py` 的 10 个信号 (trend 族 / skew 族 / basis 族)
**完全不使用成交量**。成交量只在 `_pick_universe()` 里当"品种池过滤器"用 ——
即"这个品种能不能交易", 而不是"这个品种现在该做什么"。

用户原话: "这个目前不止要看价格的, 成交量也很重要, 要引入成交量的方案的"

## 为什么成交量可能有信息 (商品期货特有)

1. **持仓量 + 成交量 = 资金流向**
   价涨 + 增仓 = 多头主动进场 (趋势健康)
   价涨 + 减仓 = 空头回补 (反弹脆弱)
   价跌 + 增仓 = 空头主动进场 (下跌加速)
   → 这是"量价配合", 比单纯价格信号多一个维度

2. **成交量是波动的先行指标**
   成交放大常伴随波动率上升 → 可用于**风险预算**而非方向

3. **成交量奇异性** (volume shock)
   突然放量常对应事件驱动的行情启动

4. **流动性溢价**
   长期低成交量的品种, 极端行情时滑点大 → 容量惩罚

## 本脚本实现的信号

    量价配合 (volume_price_confirm):
        对每个品种算 成交量变化率 与 价格变化率 的关系, 构造打分:
          + 放量上涨 → 多头确认
          + 缩量上涨 → 弱反弹 (减分)
          + 放量下跌 → 空头确认
          + 缩量下跌 → 抛压衰竭 (减分)
        做成截面 z-score, 与趋势族正交使用

    成交量冲击 (volume_shock):
        成交量相对自身长期均值的极端偏离 (滚动分位), 配合价格方向
        识别"事件驱动"的启动点

    流动性惩罚 (liquidity_penalty):
        长期低流动性品种的信号打折扣 —— 直接影响权重, 体现"小盘筛选"

    持仓量动能 (open_interest_momentum):
        若有持仓量数据: OI 变化率 + 价格方向

## 设计约束

- **无未来数据**: 所有 rolling / shift 均只用当期及之前数据
- **截面口径一致**: 沿用 `_mask_small_cs` (有效品种数不足则不开仓)
- **可单独检验**: 每个信号都要能单独算 IC 与超额, 决定是否进入组合

## 输出
    reports/pattern_events/futures_volume_signals.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quantlab.futures.futures_signals import SignalEngine, cs_rank, cs_zscore  # noqa: E402

OUT_DIR = ROOT / "reports" / "pattern_events"


# ---------------------------------------------------------------- 工具


def _signed_rank(df: pd.DataFrame) -> pd.DataFrame:
    """把截面排名映射到 [-0.5, +0.5]。"""
    return df.rank(axis=1, pct=True, na_option="keep") - 0.5


def _vol(engine: SignalEngine, window: int = 60) -> pd.DataFrame:
    v = engine.ret.rolling(window, min_periods=window // 2).std(ddof=1)
    return v * np.sqrt(252)


# ---------------------------------------------------------------- 信号


def volume_price_confirm(engine: SignalEngine, lookback: int = 20,
                          vol_window: int = 60) -> pd.DataFrame:
    """量价配合打分。

    核心: 用**成交量变化的符号**与**价格变化的符号**的乘积判断"资金是否认同价格"。

        agree  = sign(Δprice) * sign(Δvolume)
        +1 放量上涨 / 放量下跌  → 资金认同, 趋势可信
        -1 缩量上涨 / 缩量下跌  → 资金不认同, 行情脆弱

    再用成交量变化的**幅度**加权 (放量比缩量更有信息量), 并用波动率调整。

    实现细节:
      - Δvolume 用滚动中位数比值 (抗极端值), 而不是简单差分
      - 成交量本身是重尾的, 所以先取 log
      - sign 化后与 log 成交量变化相乘
    """
    vol = engine.volume.copy()
    # log 成交量, 抗重尾
    lv = np.log1p(vol.where(vol > 0))
    # 成交量相对自身长期中位数的变化 (对数比)
    base = lv.rolling(lookback, min_periods=max(lookback // 2, 5)).median()
    dv = lv - base                                   # >0 放量, <0 缩量
    # 价格变化 (用收盘价, 不做未来)
    dp = np.log(engine.close).diff(lookback)
    # 方向一致性
    sgn = np.sign(dp) * np.sign(dv)
    # 幅度: 用 |dv| 的截断值, 避免极端放量主导
    mag = dv.abs().clip(upper=3.0)
    # 只在价格变动方向明确时给分 (|dp| 大才有意义)
    strength = dp.abs().clip(upper=1.0)
    raw = sgn * mag * strength
    # 波动率调整
    vola = _vol(engine, vol_window).replace(0, np.nan)
    sig = raw / vola.replace(0, np.nan)
    return cs_zscore(cs_rank(sig))


def volume_shock(engine: SignalEngine, lookback: int = 60,
                 quant: float = 0.90) -> pd.DataFrame:
    """成交量冲击: 识别异常放量的启动点。

        shock_t = volume_t / median(volume, lookback)
        取 shock > 分位(quant) 的日子, 方向由过去 lookback 日的价格趋势决定。

    逻辑: 极端放量往往是新信息进入市场的时点; 方向用已实现趋势判定。
    """
    vol = engine.volume
    base = vol.rolling(lookback, min_periods=max(lookback // 2, 10)).median()
    ratio = (vol / base.replace(0, np.nan))
    thr = ratio.rolling(250, min_periods=120).quantile(quant)
    shock = (ratio > thr).astype(float).where(thr.notna())
    # 方向: 过去 lookback 日的价格趋势
    mom = np.log(engine.close / engine.close.shift(lookback))
    mom = mom / _vol(engine, 60).replace(0, np.nan)
    sig = shock * np.sign(mom) * cs_rank(mom).abs()
    return cs_zscore(cs_rank(sig))


def liquidity_penalty(engine: SignalEngine, lookback: int = 60,
                      min_ratio: float = 0.3) -> pd.DataFrame:
    """流动性惩罚: 长期低流动性品种的信号打折扣。

    这不是方向信号, 而是**权重调节器**:
        weight_adj = clip(rolling_adv / median_adv, min_ratio, 1.0)

    含义: 即使某品种信号很强, 若它本身流动性太差, 也不该重仓。
    直接实现了用户"小盘股筛选"的精神 —— 但比一刀切剔除更精细
    (保留信号, 只压权重, 不丢掉 alpha 来源)。
    """
    adv = engine._adv(lookback)
    med = adv.median(axis=1)
    ratio = adv.div(med.replace(0, np.nan), axis=0)
    adj = ratio.clip(lower=min_ratio, upper=1.0)
    # 归一到 [-1,1], 作为乘性调整因子
    return (adj * 2.0 - 1.0).fillna(0.0)


def open_interest_momentum(engine: SignalEngine, lookback: int = 20,
                            vol_window: int = 60) -> pd.DataFrame:
    """持仓量动能: 价量仓三者配合。

        价涨 + 增仓 → 多头主动建仓 (健康上涨)
        价跌 + 减仓 → 空头主动平仓 (空头离场)

    与"量价配合"互补: 成交量只说明"换手", 持仓量说明"净头寸变化"。
    """
    oi = getattr(engine, "oi", None)
    if oi is None or oi.empty:
        return pd.DataFrame(index=engine.close.index, columns=engine.close.columns,
                            dtype=float)
    dp = np.log(engine.close).diff(lookback)
    do = np.log(oi.replace(0, np.nan)).diff(lookback)
    # 持仓量与价格方向同号 → 顺势增仓
    raw = np.sign(dp) * np.sign(do) * dp.abs().clip(upper=1.0)
    sig = raw / _vol(engine, vol_window).replace(0, np.nan)
    return cs_zscore(cs_rank(sig))


def build_volume_signals(engine: SignalEngine) -> dict:
    sigs = {
        "vol_price_confirm": volume_price_confirm(engine),
        "vol_shock": volume_shock(engine),
        "liquidity_adj": liquidity_penalty(engine),
        "oi_momentum": open_interest_momentum(engine),
    }
    return {k: engine._mask_small_cs(v) for k, v in sigs.items()}


# ---------------------------------------------------------------- 单独检验


def ic_stats(sig: pd.DataFrame, ret: pd.DataFrame, horizon: int = 1,
             label: str = "") -> dict:
    """截面 IC: 每日信号与未来 horizon 日收益的秩相关。"""
    fwd = ret.shift(-horizon)
    common = sig.columns.intersection(ret.columns)
    s, f = sig[common], fwd[common]
    ics: list[float] = []
    ics_dates: list = []
    for dt in s.index:
        row_s, row_f = s.loc[dt], f.loc[dt]
        m = row_s.notna() & row_f.notna()
        if m.sum() < 8:
            continue
        if row_s[m].std() == 0 or row_f[m].std() == 0:
            continue
        ics.append(float(np.corrcoef(row_s[m], row_f[m])[0, 1]))
        ics_dates.append(dt)
    if not ics:
        return {"label": label, "n_days": 0}
    arr = np.array(ics)
    t = float(arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)))) if arr.std() > 0 else float("nan")
    # 逐年 IC 均值 (按**实际参与计算的日子**分组, 不能用完整日期轴)
    dts = pd.DatetimeIndex(ics_dates)
    years = dts.year.to_numpy()
    by_year = {}
    for y in np.unique(years):
        sel = years == y
        if sel.sum() >= 30:
            by_year[int(y)] = float(arr[sel].mean())
    return {
        "label": label, "n_days": len(arr),
        "ic_mean": float(arr.mean()), "ic_std": float(arr.std(ddof=1)),
        "ic_t": t, "ic_ir": float(arr.mean() / arr.std(ddof=1)) if arr.std() > 0 else None,
        "ic_positive_ratio": float((arr > 0).mean()),
        "by_year": by_year,
        "years_positive": f"{sum(1 for v in by_year.values() if v > 0)}/{len(by_year)}",
    }


def main() -> int:
    eng = SignalEngine()
    print(f"品种池 {len(eng.universe)} 个, 面板 {eng.close.shape[0]} 个交易日")
    print(f"成交量数据可用: {eng.volume.shape[0]} 行 × {eng.volume.shape[1]} 列, "
          f"非空率 {eng.volume.notna().mean().mean():.1%}")

    vsigs = build_volume_signals(eng)

    print("\n" + "=" * 92)
    print("① 成交量信号 截面 IC 检验 (1 日 / 5 日 / 20 日)")
    print("=" * 92)
    ic_rows = []
    for name, sig in vsigs.items():
        for h in (1, 5, 20):
            st = ic_stats(sig, eng.ret, horizon=h, label=f"{name}_h{h}")
            ic_rows.append(st)
            print(f"  {name:<20} h={h:<3} n={st.get('n_days', 0):>5}  "
                  f"IC={st.get('ic_mean', float('nan')):+.4f}  "
                  f"t={st.get('ic_t', float('nan')):+.2f}  "
                  f"IR={st.get('ic_ir', float('nan')):+.3f}  "
                  f"为正占比 {st.get('ic_positive_ratio', float('nan')):.0%}  "
                  f"逐年为正 {st.get('years_positive', '-')}")

    # 与现有族对比: 趋势/基差族的 IC 水平
    print("\n" + "=" * 92)
    print("② 对比: 现有各族信号的 IC 水平 (基准)")
    print("=" * 92)
    base_sigs = eng.build_all()
    base_ic = {}
    for name, sig in base_sigs.items():
        st = ic_stats(sig, eng.ret, horizon=1, label=name)
        base_ic[name] = st
        print(f"  {name:<24} IC={st.get('ic_mean', float('nan')):+.4f}  "
              f"t={st.get('ic_t', float('nan')):+.2f}  "
              f"逐年为正 {st.get('years_positive', '-')}")

    # ③ 成交量信号与趋势族的相关性 (检查正交性)
    print("\n" + "=" * 92)
    print("③ 正交性检查: 成交量信号 vs 趋势族信号的截面相关")
    print("=" * 92)
    orth = {}
    for vname, vsig in vsigs.items():
        for bname in ("trend_tsmom", "trend_xsmom", "basis_roll_yield"):
            if bname not in base_sigs:
                continue
            common = vsig.columns.intersection(base_sigs[bname].columns)
            a, b = vsig[common], base_sigs[bname][common]
            cors = []
            for dt in a.index:
                ra, rb = a.loc[dt], b.loc[dt]
                m = ra.notna() & rb.notna()
                if m.sum() < 8 or ra[m].std() == 0 or rb[m].std() == 0:
                    continue
                cors.append(float(np.corrcoef(ra[m], rb[m])[0, 1]))
            if cors:
                orth[f"{vname}_vs_{bname}"] = float(np.mean(cors))
                print(f"  {vname:<20} vs {bname:<20} 平均相关 {np.mean(cors):+.3f}")

    out = {
        "note": "成交量信号族 —— 单独 IC 检验结果",
        "universe_size": len(eng.universe),
        "volume_coverage": float(eng.volume.notna().mean().mean()),
        "volume_ic": ic_rows,
        "baseline_ic": base_ic,
        "orthogonality": orth,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "futures_volume_signals.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\n结果已写入 {OUT_DIR / 'futures_volume_signals.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

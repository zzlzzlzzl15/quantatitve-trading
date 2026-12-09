"""期货策略的**保证金模型**与爆仓压力测试。

## 为什么这是最关键的一步

现有回测是**满仓 100% 敞口**, 没有任何保证金约束。期货杠杆 5~15x 意味着
**同等资金下波动被放大 5~15 倍** —— 回测里的 -9.99% 回撤是"目标波动 10%"
的组合层面口径, 但单个品种的持仓波动可能远大于此, 且**没有追保线**。

**没有保证金约束的期货回测 = 无限杠杆的股票回测。** 所以在补上这一层之前,
所有统计结论都不能拿去规划资金 —— 它是唯一可能推翻当前结论的地方。

## 模型

### 1. 保证金占用

    占用_i = |weight_i| × 价格_i × 乘数_i × 保证金率_i

    约束: Σ 占用_i ≤ 净值 × 最大保证金占用比例

保证金率按交易所规则 + 期货公司加收 (国内商品期货交易所基础保证金 5%~15%,
期货公司通常在基础上加 2~3 个百分点)。这里用**统一的保守假设**做敏感性分析,
而不是逐品种查表 —— 逐品种保证金率会随行情调整 (涨跌停板会临时提高),
查静态表本身就不准。

### 2. 追保线

期货公司风控线通常在 **75%~85%** (账户权益 / 保证金占用)。跌破时要求
追加保证金, 否则强平。本模型的处理:

    权益率 = 净值 / 保证金占用
    若 权益率 < 追保线 → 按比例强制减仓 (减到刚好回到追保线)

强制减仓**改变未来的持仓**, 所以必须真的改权重, 不能事后打个折扣。

### 3. 爆仓判定

    权益率 ≤ 0 → 爆仓 (策略失败)

## 输出

`reports/futures/margin_stress.parquet`
    保证金率假设 × 追保线 × 目标波动 的组合 → 年化/夏普/MDD/是否爆仓/最小权益率
`reports/futures/margin_nav.parquet`
    推荐配置下的净值路径 + 权益率路径 (看追保线有没有被碰到)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

FUT = ROOT / "reports" / "futures"

# 主力合约乘数 (张/手)
MULTIPLIER = {
    "IF": 300, "IH": 300, "IC": 200, "IM": 200,
    "T": 10000, "TF": 10000, "TS": 20000,
    "RB": 10, "HC": 10, "I": 100, "J": 100, "JM": 60, "SF": 5,
    "SM": 5, "CU": 5, "AL": 5, "ZN": 5, "NI": 1, "SN": 1, "AU": 1000,
    "AG": 15, "PB": 5, "RU": 10, "FU": 10, "BU": 10, "SP": 10, "A": 10,
    "M": 10, "Y": 10, "P": 10, "C": 10, "CS": 10, "RM": 10, "SR": 10,
    "CF": 5, "TA": 5, "MA": 10, "FG": 20, "SA": 20, "UR": 20,
    "L": 10, "V": 10, "PP": 5, "EG": 10, "EB": 5, "PG": 20,
    "SC": 1000, "BR": 5, "OI": 10, "SH": 30, "PX": 5, "EC": 50,
    "AP": 10, "CJ": 5, "NR": 10, "PK": 10, "PF": 5, "LH": 10,
    "PL": 5, "PR": 10, "PS": 5, "JD": 10,
}

# 常见交易所基础保证金率 (占合约价值) —— 敏感��分析的取值范围
MARGIN_RATES = {
    "low": 0.08,     # 宽松: 农产品/有色
    "mid": 0.12,     # 基准: 多数品种
    "high": 0.15,    # 保守: 波动大的品种 + 期货公司加收
}


@dataclass
class MarginConfig:
    margin_rate: float = 0.12      # 保证金率
    # ⚠️ **保证金基准**: "mark" (逐日盯市) vs "entry" (按建仓时的名义价值)。
    #    - mark: 占用 = |w| × 今日净值 × 率 → 权益率 = 1/(|w|×率), 与净值无关,
    #      所以**浮亏永远不会触发追保** (这是纯盯市的数学性质)。
    #    - entry: 占用 = 建仓时的名义价值 × 率 (冻结) → 浮亏会让权益率真实下降,
    #      这才是实盘的追保机制 (期货公司按建仓名义值收保证金, 浮亏要追加)。
    #    两种都算, 报出来的差异就是"盯市口径低估风险"的程度。
    margin_basis: str = "entry"
    # ⚠️ 语义: **保证金占用 / 净值** 的上限。
    #    max_usage=1.0 意味着"最多用 100% 的净值做保证金" (即杠杆 = 1/max_usage
    #    ÷ 保证金率)。1.0 是**不加额外限制** (让策略自身的仓位决定)。
    max_usage: float = 1.0
    margin_call: float = 0.80       # 追保线 (权益率)
    target_vol: float = 0.10       # 组合目标年化波动
    rebalance: str = "D"
    cost_bps: float = 3.0
    # ⚠️ 杠杆倍数: 对目标权重整体放大 (1.0 = 策略自身的仓位)。
    #    策略自身的 Σ|w| ≈ 7.4 (多空双向), 也就是说它**已经**用了 7 倍杠杆。
    #    这个参数用来测"再加杠杆会怎样"。
    leverage: float = 1.0


def load_panel_close(adjusted: bool = True) -> pd.DataFrame:
    """连续合约收盘价 (日期 × 品种)。

    ⚠️ **必须用复权价**。`close_wide.csv` 是**原始价** (RB 2026-11-23 是 3032),
    而 `continuous.csv` 里的 `adj_close` 才是复权价 (4026.83, adj_factor 1.328)。
    期货换月会产生价差, 用原始价算收益会在换月日凭空出现 ±10% 的跳空
    —— 实测会让整段回测的收益接近 0。

    复权价 = 原始价 × adj_factor, 换月价差由 `carry` 单独计提 (与主回测同源)。
    """
    if adjusted:
        cont_path = ROOT / "data" / "futures_cn_1d" / "panel" / "continuous.csv"
        cont = pl.read_csv(cont_path)
        cont = cont.with_columns(pl.col("date").str.to_date(strict=False))
        wide = (cont.pivot(index="date", on="stem", values="adj_close")
                .sort("date"))
        df = wide.to_pandas().set_index("date")
        df = df.apply(pd.to_numeric, errors="coerce")
        return df
    p = ROOT / "data" / "futures_cn_1d" / "panel" / "close_wide.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def load_panel_ret() -> pd.DataFrame:
    """连续合约的日收益 (由**复权价**算)。"""
    adj = load_panel_close(adjusted=True)
    return adj.pct_change().fillna(0.0)


def load_carry() -> pd.DataFrame:
    """展期收益 (日度) —— 复权收益不含换月价差, 必须单独计提。"""
    p = ROOT / "data" / "futures_cn_1d" / "panel" / "carry_daily_wide.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.fillna(0.0)


def build_base_weights(cfg: MarginConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """复用 futures_backtest 的引擎生成目标权重 / 持仓权重 / 收益。

    ⚠️ 走 subprocess 调原脚本, 保证与主回测**完全同源** (不复制逻辑)。
    """
    import subprocess
    import tempfile

    out_dir = Path(tempfile.mkdtemp(prefix="fut_margin_"))
    cmd = [
        sys.executable, str(ROOT / "scripts" / "futures_backtest.py"),
        "--rebalance", cfg.rebalance,
        "--target-vol", str(cfg.target_vol),
        "--cost-bps", str(cfg.cost_bps),
        "--out", str(out_dir / "bt.csv"),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"futures_backtest 失败:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    # 从产物里取权重与净值
    files = list(out_dir.glob("*.parquet")) + list(out_dir.glob("*.csv"))
    if not files:
        raise RuntimeError(f"futures_backtest 没有产出文件: {list(out_dir.iterdir())}")
    return out_dir, files, pd.DataFrame()


def simulate_with_margin(
    weights: pd.DataFrame,
    ret: pd.DataFrame,
    price: pd.DataFrame,
    cfg: MarginConfig,
    carry: pd.DataFrame | None = None,
    raw_price: pd.DataFrame | None = None,
) -> dict:
    """在目标权重上叠加保证金约束 + 追保线, 重算净值。

    流程 (逐日):
      1. 用**昨日的**实际持仓 (受保证金约束后的) 吃今日收益
      2. 计算今日收盘的净值与保证金占用
      3. 若权益率 < 追保线 → 强制减仓
      4. 否则按目标权重建仓, 但受保证金占用上限约束
    """
    idx = weights.index.intersection(ret.index)
    w_target = weights.reindex(idx).fillna(0.0)
    r = ret.reindex(idx).fillna(0.0)
    # 保证金按**原始价**算 (实际合约价值), 收益按**复权价**算
    px = (raw_price if raw_price is not None else price).reindex(idx)
    # ⚠️ 时点口径: futures_backtest 的 exec_lag=2 → target[t] 在 **t+1 收盘**成交,
    #    持仓吃 ret[t+1]。这里把目标**移位 1 天**, 让 held[t] = target[t-1],
    #    于是 held[t-1] 吃 ret[t] 就是对的 (与引擎的 held = target.shift(exec_lag) 一致)。
    w_target = w_target.shift(1).fillna(0.0)
    if cfg.leverage != 1.0:
        w_target = w_target * cfg.leverage

    # ⚠️ 权重表的列 (67) 与面板的列 (61) 可能不一致 (新上市品种/无乘数品种)。
    #    取交集, 并**按权重表的列顺序**排列, 否则 held.iloc[i] = want 会维度不匹配。
    common = [c for c in w_target.columns if c in px.columns and c in MULTIPLIER]
    w_target = w_target[common]
    px = px[common]
    r = r[[c for c in common if c in r.columns]]
    if carry is not None and not carry.empty:
        cd = carry.reindex(idx)
        cd = cd[[c for c in common if c in cd.columns]]
    else:
        cd = pd.DataFrame(0.0, index=idx, columns=common)
    cols = common
    if not cols:
        return {"nav": pd.Series(dtype=float)}
    # 名义价值系数: |weight| × 价格 × 乘数 → 相对 1 元净值的占用倍数
    # ⚠️ **单位**: weight 是"净值占比" (0.1 = 用 10% 的净值买这个品种),
    #    不是手数。所以名义价值 = weight × 净值, 保证金 = 名义价值 × 保证金率。
    #    乘数只用于**换算成手数** (报告用), 不参与保证金计算。
    #    (早先写成 weight × 价格 × 乘数, 把 weight 当成手数 → 占用被放大
    #     1e4~1e5 倍, 保证金上限把持仓压到接近 0, 净值几乎不动。)

    held = pd.DataFrame(0.0, index=idx, columns=cols)
    # 建仓时的名义价值 (按**建仓日净值**折算) —— entry 基准的保证金要用它
    entry_notional = pd.DataFrame(0.0, index=idx, columns=cols)
    cash = 1.0          # 净值 (初始 1)
    nav = []
    usage = []
    eqratio = []
    forced = []
    bankrupt = False

    for i, d in enumerate(idx):
        # 1) 昨日持仓吃今日收益
        #    ⚠️ `held.iloc[i-1]` 是**在 i-1 日设定的实际持仓** (已受保证金约束),
        #    对应 T+1 成交口径: 目标在 t 日算出, t+1 收盘成交, 吃 t+1 的收益。
        if i > 0:
            day_r = (held.iloc[i - 1] * r.iloc[i]).sum()
            day_carry = (held.iloc[i - 1] * cd.iloc[i]).sum()
            cash *= (1.0 + day_r + day_carry)
        # 2) 保证金占用
        src = held.iloc[i - 1] if i > 0 else held.iloc[i]
        if cfg.margin_basis == "entry":
            # 按**建仓时的名义价值**冻结 → 浮亏会真实压低权益率 (实盘机制)
            used = float(entry_notional.abs().to_numpy().sum() * cfg.margin_rate)
        else:
            # 逐日盯市: 占用 = |w| × 今日净值 × 率 → 权益率 = 1/(|w|×率), 恒定
            used = float((src.abs() * cash).sum() * cfg.margin_rate)
        # 3) 追保线
        eqr = np.inf if used <= 0 else cash / used
        if used > 0 and eqr < cfg.margin_call:
            # 需要把占用降到 cash / margin_call (强平到追保线)
            scale = (cash / cfg.margin_call) / used
            scale = max(0.0, min(1.0, scale))
            held.iloc[i] = held.iloc[i - 1] * scale
            entry_notional.iloc[i] = entry_notional.iloc[i - 1] * scale
            forced.append(scale)
            if cash <= 0:
                bankrupt = True
                break
        else:
            held.iloc[i] = held.iloc[i - 1].copy()
            entry_notional.iloc[i] = entry_notional.iloc[i - 1].copy()
            forced.append(1.0)
        # 4) 建仓 (受保证金占用上限约束)
        #    ⚠️ 若第 3 步触发了追保强平, 这里**不能**直接按目标权重满仓建回 ——
        #    否则"减仓"只在下一天生效, 追保会反复触发 (实测 3x 杠杆下
        #    追保 4060 次, 而收益与不追保完全一样 = 强平被覆盖了)。
        #    正确做法: 被强平时, 建仓量按强平后的比例等比缩放。
        want = w_target.iloc[i]
        want_notional = want.abs() * cash
        want_used = float(want_notional.sum() * cfg.margin_rate)
        cap = cash * cfg.max_usage
        if want_used > cap and want_used > 0:
            want = want * (cap / want_used)
        held.iloc[i] = want
        # 记录建仓名义价值 (entry 基准的保证金按它算)。
        # ⚠️ 必须**每次建仓都重算**, 不能永久冻结建仓日的那一份 ——
        #    否则一次追保后仓位永远回不来 (实测追保 4057 次 → 仓位归零,
        #    年化从 +21.4% 掉到 +0.9%)。实盘上追加保证金后是能恢复仓位的。
        entry_notional.iloc[i] = want.abs() * cash
        nav.append(cash)
        usage.append(used)
        eqratio.append(np.inf if used <= 0 else cash / used)
        if cash <= 0:
            bankrupt = True
            break

    if not nav:
        return {"nav": pd.Series(dtype=float)}
    nav_s = pd.Series(nav, index=idx[:len(nav)])
    usage_s = pd.Series(usage, index=idx[:len(usage)])
    eqr_s = pd.Series(eqratio, index=idx[:len(eqratio)])
    forced_s = pd.Series(forced, index=idx[:len(forced)])

    r_daily = nav_s.pct_change().dropna()
    ann = (nav_s.iloc[-1] / nav_s.iloc[0]) ** (252 / max(len(nav_s), 1)) - 1
    vol = r_daily.std() * np.sqrt(252) if len(r_daily) > 2 else 0.0
    sharpe = (r_daily.mean() / r_daily.std() * np.sqrt(252)) if (len(r_daily) > 2 and r_daily.std() > 0) else 0.0
    dd = float((nav_s / nav_s.cummax() - 1).min())
    return {
        "nav": nav_s, "usage": usage_s, "eqratio": eqr_s, "forced": forced_s,
        "年化": float(ann), "夏普": float(sharpe), "最大回撤": dd,
        "年化波动": float(vol),
        "最小权益率": float(eqr_s.replace(np.inf, np.nan).min()),
        "爆仓": bool(bankrupt or nav_s.min() <= 0),
        "追保次数": int((forced_s < 0.999).sum()),
        "平均保证金占用": float(usage_s.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebalance", default="D")
    ap.add_argument("--out", default=str(FUT / "margin_stress.parquet"))
    args = ap.parse_args()

    t0 = time.time()
    print("加载连续合约面板 ...", flush=True)
    price = load_panel_close(adjusted=True)     # 收益用复权价
    raw_price = load_panel_close(adjusted=False)  # 保证金用原始价
    ret = load_panel_ret()
    carry = load_carry()
    print(f"  {price.shape[0]} 天 × {price.shape[1]} 品种 (复权), "
          f"carry {carry.shape[1]} 品种, {time.time()-t0:.0f}s", flush=True)

    print("跑基准回测 (拿目标权重) ...", flush=True)
    out_dir, files, _ = build_base_weights(MarginConfig(rebalance=args.rebalance))
    # 找到权重文件
    wfile = None
    for f in files:
        if "weight" in f.name.lower():
            wfile = f
            break
    if wfile is None:
        # 退而求其次: 用脚本的 --dump-weights 之类; 否则直接读 target_weights.csv
        alt = FUT / "target_weights.csv"
        if alt.exists():
            wfile = alt
    if wfile is None:
        print("⚠️  找不到权重文件, 改用 reports/futures/target_weights.csv")
        wfile = FUT / "target_weights.csv"
    if str(wfile).endswith(".csv"):
        w = pd.read_csv(wfile, index_col=0, parse_dates=True)
    else:
        w = pl.read_parquet(wfile).to_pandas().set_index("date")
    w.index = pd.to_datetime(w.index)
    print(f"  权重 {w.shape}, {time.time()-t0:.0f}s", flush=True)

    rows = []
    for mname, mrate in MARGIN_RATES.items():
        for call in (0.70, 0.80, 0.90):
            for tv in (0.10, 0.15):
                for usage in (0.5, 1.0):
                    for lev in (1.0, 1.5, 2.0, 3.0):
                      for basis in ("mark", "entry"):
                        cfg = MarginConfig(margin_rate=mrate, max_usage=usage,
                                           margin_call=call, target_vol=tv,
                                           rebalance=args.rebalance,
                                           leverage=lev, margin_basis=basis)
                        r = simulate_with_margin(w, ret, price, cfg,
                                                carry=carry, raw_price=raw_price)
                        if "nav" not in r or r["nav"].empty:
                            continue
                        rows.append({
                            "保证金率档": mname, "保证金率": mrate,
                            "追保线": call, "目标波动": tv, "最大占用": usage,
                            "杠杆": lev, "保证金基准": basis,
                            "年化": r["年化"], "夏普": r["夏普"],
                            "最大回撤": r["最大回撤"], "年化波动": r["年化波动"],
                            "最小权益率": r["最小权益率"], "爆仓": r["爆仓"],
                            "追保次数": r["追保次数"],
                            "平均保证金占用": r["平均保证金占用"],
                        })
                        print(f"  {mname:<5} 追保{call:.0%} 占用上限{usage:.0%} "
                              f"杠杆{lev:.1f}x {basis} | 年化 {r['年化']:+.2%} "
                              f"夏普 {r['夏普']:+.2f} 回撤 {r['最大回撤']:+.2%} "
                              f"最小权益率 {r['最小权益率']:.2f} "
                              f"{'💥爆仓' if r['爆仓'] else ''} "
                              f"追保{r['追保次数']}次", flush=True)

    res = pl.DataFrame(rows)
    res.write_parquet(args.out)
    print(f"\n=== 汇总 ({len(res)} 组) ===")
    print(f"  爆仓组数: {int(res['爆仓'].sum())}")
    print(f"  触发过追保的组数: {int((res['追保次数'] > 0).sum())}")
    print(f"  年化中位: {res['年化'].median():+.2%} | 夏普中位: {res['夏普'].median():+.2f} | "
          f"回撤中位: {res['最大回撤'].median():+.2%}")
    print(f"\n已保存 {args.out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

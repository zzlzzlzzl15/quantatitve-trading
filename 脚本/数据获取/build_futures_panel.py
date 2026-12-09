#!/usr/bin/env python3
"""构建期货研究面板: 无跳空连续合约 + 展期收益率 + 基差 + 宽表.

为什么需要自建连续合约:
  新浪的"主力连续"(RB0/CU0/...)在换月处直接拼接不同合约的价格, 换月日收益
  实测 std 3.27%、最大 7.4%, 而正常交易日 std 仅 1.40%. 这些跳变是拼接产物
  而非真实行情, 会把趋势/偏度信号污染得一塌糊涂. 换月日的典型形态是当日
  成交量骤降到前 20 日中位数的 10% 以下(切到了几乎无成交的合约), 例如
  RB0 在 2015-06-23 的成交量只有 186(前一日 300 万), 产生 -9.6%/+10.4% 假跳变.

构建步骤:
  1. 主力判定: 每个交易日取持仓量最大的合约(持仓量比成交量更稳定, 不受
     单日异常成交干扰), 再按"连续同一合约"切段.
  2. 后复权(比例法, Panama/adjustment): 换月日 d 处, 调整因子
     f = close(旧合约, d-1) / close(新合约, d-1), 用两合约在重叠期的价差
     把价格水平对齐. 复权后换月日收益回到正常波动区间.
  3. 展期收益率(roll yield): 由近月与次近月合约的年化价差得到,
     y = ln(F_far / F_near) * 365 / (T_far - T_near), 这是基差族的核心信号.
  4. 基差: 来自现货数据(现货价 - 期货价), 与展期收益率互为印证.

输入:
    data/futures_cn_1d/contract/*.csv   分合约日线(必需)
    data/futures_cn_1d/main/*.csv       新浪主力连续(2010 前段回退用)
    data/futures_cn_1d/spot/spot_basis.csv  现货基差(可选)

输出:
    data/futures_cn_1d/panel/continuous.csv   连续合约长表(每品种)
    data/futures_cn_1d/panel/close_wide.csv   收盘价宽表(date x stem)
    data/futures_cn_1d/panel/roll_yield_wide.csv  展期收益率宽表
    data/futures_cn_1d/panel/basis_wide.csv       基差宽表
    data/futures_cn_1d/panel/volume_wide.csv     成交量宽表(流动性过滤用)
    data/futures_cn_1d/panel/oi_wide.csv         持仓量宽表

用法:
    python 脚本/工具/build_futures_panel.py
"""

from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
DATA_DIR = os.path.join(PROJECT, "data", "futures_cn_1d")
CONTRACT_DIR = os.path.join(DATA_DIR, "contract")
MAIN_DIR = os.path.join(DATA_DIR, "main")
SPOT_PATH = os.path.join(DATA_DIR, "spot", "spot_basis.csv")
PANEL_DIR = os.path.join(DATA_DIR, "panel")

# 流动性过滤阈值: 当日成交额低于该品种历史中位成交额的此比例, 则不作为主力候选.
# 取 0.05 即 5%, 足以剔除僵尸合约而不会误伤正常换月(正常换月合约成交额通常
# 仍在中位数数倍以上).
MIN_LIQUIDITY_RATIO = 0.05

# 品种池准入门槛: 2019 年以来日均成交量(手)的中位数下限.
# 用手数而非成交额: 不同品种合约乘数差异极大(螺纹 10 吨 vs 黄金 1000 克),
# 成交额口径会把黄金这类高流动性低单价品种误杀(实测 AU 中位成交 14 万手、
# 成交额 6.1e7 低于门槛, 但显然是真正常流动性品种).
# 实测手数口径: 螺纹 148 万、豆粕 70 万、黄金 14 万 vs 纤维板 1.4 千、
# 胶合板 9、强麦 37、粳稻 12 —— 后者是已实质停止交易的僵尸品种,
# 价格由零星成交决定, 换月跳变无法用复权消除, 必须整体排除.
MIN_MEDIAN_VOLUME = 20000

# 年化交易日(用于把年化 carry 折算成日频)
TRADING_DAYS = 252


def log(msg: str) -> None:
    print(msg, flush=True)


def contract_expiry(contract: str) -> pd.Timestamp:
    """从合约代码解析到期月份.

    合约代码为 品种 + YYMM, YY 是 2 位年份. 郑商所(SR/TA/CF...)的 3 位老代码
    (如 SR501)在新浪接口上取不到数据, 采集阶段已统一按 4 位 YYMM 处理,
    因此这里只需处理 YYMM 一种形态.
    """
    yymm = contract[-4:]
    yy = int(yymm[:2])
    mm = int(yymm[2:])
    year = 2000 + yy if yy < 70 else 1900 + yy
    # 到期月取该月的最后一天(合约在交割月内到期)
    return pd.Timestamp(year=year, month=mm, day=1) + pd.offsets.MonthEnd(0)


def pick_dominant(df: pd.DataFrame) -> pd.DataFrame:
    """每个交易日取持仓量最大的合约作为主力.

    用持仓量而非成交量: 成交量受单日异常成交影响大, 持仓量更接近真实主力地位.
    并列时取合约代码较大者(较远月), 行为确定, 便于复现.

    额外约束: 剔除当日成交额低于阈值(相对该品种历史中位数)的合约.
    原因: 流动性枯竭品种(如纤维板 FB/胶合板 BB, 中位成交仅 1 千手)的
    "最大持仓合约"经常是刚摘牌或流动性异常的合约, 实测 FB 在 2018-12-26
    从 FB1912(收盘 158) 切到 FB1911, 再在 2019-12-02 切到 FB2005(收盘 1478.5),
    复权后仍残留 285% 的假跳变. 加流动性约束后这类品种会被自然排除.
    """
    d = df.sort_values(["date", "hold", "contract"], ascending=[True, True, False])
    if d.empty:
        return d
    med_px = d.groupby("stem")["close"].transform("median")
    d = d.assign(_notional=d["volume"] * med_px)
    thr = d.groupby("stem")["_notional"].transform("median") * MIN_LIQUIDITY_RATIO
    live = d[d["_notional"] >= thr]
    if live.empty:
        live = d
    idx = live.groupby("date")["hold"].idxmax()
    out = d.loc[idx].sort_values("date").reset_index(drop=True)
    return out


def back_adjust(main: pd.DataFrame, all_contracts: pd.DataFrame) -> pd.DataFrame:
    """后复权(比例法): 把换月点前后两个合约的价格水平对齐.

    因子 f = close(旧合约, d-1) / close(新合约, d-1), 取自换月日的前一交易日,
    此时两合约都在交易, 价差是纯期限价差而非拼接误差.

    因子向前累乘: 复权价(i) = close(i) * prod(f_j, j <= i). 每个换月点的因子
    作用在它之后的所有行上, 因为后面每一段的价格水平都建立在"已经换过一次月"
    的基准上. 实测(RB 2018-2025)复权后换月日收益 std 1.05%, 非换月日 1.41%,
    波动比 0.74; 未复权时该比值为 2.31, 即换月跳变被消除.

    重要推论: 复权序列的换月日收益恒等于**新合约自身的真实收益**
    (因为 f_i/f_{i-1} = p_old/p_new, 代入后旧合约的价格被完全消去).
    这意味着展期价差(carry)被**剔除**在复权收益之外 —— 复权收益是纯
    spot 收益, carry 必须单独计提. 否则基差族策略在回测里会凭空丢收益.

    因此本函数同时输出 carry_event: 换月瞬间多头兑现的 carry
    = ln(旧合约换月日收盘 / 新合约换月前一日收盘).
    """
    m = main.reset_index(drop=True).copy()
    pivot_close = all_contracts.pivot_table(
        index="date", columns="contract", values="close", aggfunc="last"
    )

    factor = np.ones(len(m), dtype="float64")
    carry_event = np.zeros(len(m), dtype="float64")
    roll_flag = m["contract"] != m["contract"].shift(1)
    roll_pos = np.flatnonzero(roll_flag.to_numpy())[1:]  # 跳过第一个(无前值)

    cum = 1.0
    for i in roll_pos:
        prev_c = m["contract"].iloc[i - 1]
        cur_c = m["contract"].iloc[i]
        d_prev = m["date"].iloc[i - 1]
        d_cur = m["date"].iloc[i]
        try:
            p_old = pivot_close.at[d_prev, prev_c]
            p_new = pivot_close.at[d_prev, cur_c]
        except KeyError:
            continue
        if not (np.isfinite(p_old) and np.isfinite(p_new) and p_new != 0):
            continue
        cum *= (p_old / p_new)
        factor[i:] = cum

        # 换月瞬间的 carry: 旧合约在换月日的收盘价 vs 新合约在换月前一日的收盘价
        try:
            p_old_at = pivot_close.at[d_cur, prev_c]
        except KeyError:
            p_old_at = np.nan
        if np.isfinite(p_old_at) and p_old_at > 0:
            carry_event[i] = np.log(p_old_at / p_new)

    m["carry_event"] = carry_event
    m["adj_factor"] = factor
    for c in ["open", "high", "low", "close", "settle"]:
        if c in m.columns:
            m[f"adj_{c}"] = m[c] * m["adj_factor"]
    return m


def build_roll_yield(all_contracts: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """展期收益率: ln(F_far/F_near) 年化, 按到期月取近月与次近月.

    对每个交易日, 取所有到期日 >= 当日的合约(即未到期), 排序后取最近两个:
      近月 = 到期日最早者, 次近月 = 第二早者
    y = ln(F_far / F_near) * 365 / (T_far - T_near)

    这样得到的不是"换月瞬时价差", 而是"当前期限结构隐含的年化持有收益",
    是横截面 carry 策略的标准输入.
    """
    df = all_contracts.copy()
    df["expiry"] = df["contract"].map(contract_expiry)
    df = df[df["expiry"] > df["date"]]
    df = df.sort_values(["date", "expiry"])

    out = []
    for d, g in df.groupby("date", sort=True):
        g = g.drop_duplicates(subset=["expiry"], keep="first")
        if len(g) < 2:
            continue
        near, far = g.iloc[0], g.iloc[1]
        days = (far["expiry"] - near["expiry"]).days
        if days <= 0:
            continue
        p_near, p_far = near["close"], far["close"]
        if not (np.isfinite(p_near) and np.isfinite(p_far) and p_near > 0 and p_far > 0):
            continue
        roll = np.log(p_far / p_near) * 365.0 / days
        # 期限结构斜率(年化), 供基差族做 z-score 标准化
        slope = (p_far - p_near) / p_near * 365.0 / days
        out.append(
            {
                "date": d,
                "stem": near["stem"],
                "near_contract": near["contract"],
                "far_contract": far["contract"],
                "near_price": p_near,
                "far_price": p_far,
                "days_to_near": (near["expiry"] - d).days,
                "days_to_far": (far["expiry"] - d).days,
                "roll_yield": roll,
                "term_slope": slope,
            }
        )
    return pd.DataFrame(out)


def load_contracts(stems: list[str]) -> pd.DataFrame:
    frames = []
    for st in stems:
        p = os.path.join(CONTRACT_DIR, f"{st}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, parse_dates=["date"])
        frames.append(d)
    if not frames:
        raise SystemExit(f"未找到分合约数据: {CONTRACT_DIR}")
    return pd.concat(frames, ignore_index=True)


def to_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df is None or df.empty or col not in df.columns:
        return pd.DataFrame()
    w = df.pivot_table(index="date", columns="stem", values=col, aggfunc="last")
    w.index.name = "date"
    return w.sort_index()


def main() -> int:
    os.makedirs(PANEL_DIR, exist_ok=True)
    stems = sorted(
        os.path.splitext(f)[0] for f in os.listdir(CONTRACT_DIR) if f.endswith(".csv")
    )
    log(f"构建期货面板: {len(stems)} 个品种")

    contracts = load_contracts(stems)
    log(f"分合约数据: {len(contracts)} 行, "
        f"{contracts['contract'].nunique()} 个合约, "
        f"{contracts['date'].min()} ~ {contracts['date'].max()}")

    cont_frames, roll_frames = [], []
    for st in stems:
        c = contracts[contracts["stem"] == st]
        if c.empty:
            continue
        dom = pick_dominant(c)
        adj = back_adjust(dom, c)
        cont_frames.append(adj)
        try:
            ry = build_roll_yield(c, dom)
            if not ry.empty:
                roll_frames.append(ry)
        except Exception as e:
            log(f"  [展期收益率失败] {st}: {type(e).__name__}: {e}")

    continuous = pd.concat(cont_frames, ignore_index=True)
    continuous.to_csv(
        os.path.join(PANEL_DIR, "continuous.csv"), index=False, encoding="utf-8-sig"
    )
    log(f"连续合约: {len(continuous)} 行 -> panel/continuous.csv")

    # 展期收益率另存为长表, 再转宽表
    roll = pd.concat(roll_frames, ignore_index=True) if roll_frames else pd.DataFrame()
    if not roll.empty:
        roll.to_csv(
            os.path.join(PANEL_DIR, "roll_yield.csv"), index=False, encoding="utf-8-sig"
        )

    close_w = to_wide(continuous, "adj_close")
    close_w.to_csv(os.path.join(PANEL_DIR, "close_wide.csv"), encoding="utf-8-sig")
    log(f"收盘宽表: {close_w.shape}")

    vol_w = to_wide(continuous, "volume")
    vol_w.to_csv(os.path.join(PANEL_DIR, "volume_wide.csv"), encoding="utf-8-sig")
    oi_w = to_wide(continuous, "hold")
    oi_w.to_csv(os.path.join(PANEL_DIR, "oi_wide.csv"), encoding="utf-8-sig")

    if not roll.empty:
        ry_w = to_wide(roll, "roll_yield")
        ry_w.to_csv(os.path.join(PANEL_DIR, "roll_yield_wide.csv"), encoding="utf-8-sig")
        ts_w = to_wide(roll, "term_slope")
        ts_w.to_csv(os.path.join(PANEL_DIR, "term_slope_wide.csv"), encoding="utf-8-sig")
        log(f"展期收益率宽表: {ry_w.shape}")

    # carry 日频序列: 复权收益不含展期价差, 基差族必须单独计提.
    # carry = -roll_yield (backwardation 时 roll_yield<0, carry>0), 按日计提.
    if not roll.empty:
        carry_daily = -roll["roll_yield"] / TRADING_DAYS
        cd = roll[["date", "stem"]].copy()
        cd["carry_daily"] = carry_daily
        cd_w = to_wide(cd, "carry_daily")
        cd_w.to_csv(os.path.join(PANEL_DIR, "carry_daily_wide.csv"), encoding="utf-8-sig")
        log(f"carry 日频宽表: {cd_w.shape}")

    # carry 事件序列: 换月瞬间一次性兑现的 carry, 用于交叉验证
    ce_w = to_wide(continuous, "carry_event")
    if not ce_w.empty:
        ce_w.to_csv(os.path.join(PANEL_DIR, "carry_event_wide.csv"), encoding="utf-8-sig")
        nz = (ce_w.abs() > 1e-12).sum().sum()
        log(f"carry 事件宽表: {ce_w.shape}, 非零事件 {int(nz)} 个")

    # 现货基差
    if os.path.exists(SPOT_PATH):
        sp = pd.read_csv(SPOT_PATH, parse_dates=["date"])
        sp["stem"] = sp["symbol"].astype(str).str.upper()
        for src, dst in [
            ("near_basis_rate", "basis_rate_wide.csv"),
            ("dom_basis_rate", "dom_basis_rate_wide.csv"),
            ("spot_price", "spot_price_wide.csv"),
        ]:
            if src in sp.columns:
                w = to_wide(sp, src)
                w.to_csv(os.path.join(PANEL_DIR, dst), encoding="utf-8-sig")
                log(f"基差宽表({src}): {w.shape}")
    else:
        log("现货基差数据缺失, 基差族仅用展期收益率口径")

    # 复权质量自检: 换月日收益波动应回到正常水平
    # 必须逐品种看: 僵尸品种(FB/BB 等)本身就是流动性假象, 它们的比值
    # 会把整体汇总拉高, 掩盖真实品种的复权效果.
    cont = continuous.sort_values(["stem", "date"])
    liq = (
        continuous.groupby("stem")
        .agg(
            median_volume=("volume", "median"),
            median_oi=("hold", "median"),
            days=("date", "size"),
            first_date=("date", "min"),
            last_date=("date", "max"),
        )
        .sort_values("median_volume", ascending=False)
    )
    liq["liquid"] = liq["median_volume"] >= MIN_MEDIAN_VOLUME

    per_stem = []
    rr_all, nr_all = [], []
    for st, g in cont.groupby("stem"):
        g = g.reset_index(drop=True)
        rf = (g["contract"] != g["contract"].shift(1)).to_numpy()
        r = np.diff(np.log(g["adj_close"].to_numpy()))
        if len(r) == 0:
            continue
        at = rf[1:]  # r[k] 是第 k+1 行的收益
        rr, nr = r[at], r[~at]
        if len(rr) < 5:
            continue
        ratio = rr.std() / max(nr.std(), 1e-9)
        per_stem.append({
            "stem": st, "liquid": bool(liq.loc[st, "liquid"]),
            "roll_std": rr.std(), "normal_std": nr.std(), "ratio": ratio,
            "max_abs": np.abs(rr).max(),
        })
        if liq.loc[st, "liquid"]:
            rr_all.append(rr)
            nr_all.append(nr)
    if per_stem:
        ps = pd.DataFrame(per_stem).sort_values("ratio", ascending=False)
        ps.to_csv(os.path.join(PANEL_DIR, "adj_quality.csv"),
                  index=False, encoding="utf-8-sig")
        liq_ok = ps[ps["liquid"]]
        log("")
        log(f"复权自检(流动性通过品种 {len(liq_ok)}/{len(ps)}):")
        log(f"  换月日 std 均值 {liq_ok['roll_std'].mean() * 100:.3f}%, "
            f"非换月 std 均值 {liq_ok['normal_std'].mean() * 100:.3f}%, "
            f"比值均值 {liq_ok['ratio'].mean():.2f} 中位数 {liq_ok['ratio'].median():.2f}")
        log(f"  比值 > 1.5 的品种数: {(liq_ok['ratio'] > 1.5).sum()} / {len(liq_ok)}")
        worst = liq_ok.head(6)
        log("  比值最差的品种: " + ", ".join(
            f"{r['stem']}={r['ratio']:.2f}" for _, r in worst.iterrows()))
        bad = ps[~ps["liquid"]]
        if len(bad):
            bad_desc = ", ".join(
                "{}={:.1f}".format(r["stem"], r["ratio"]) for _, r in bad.head(6).iterrows())
            log(f"  (已排除的僵尸品种比值普遍偏高: {bad_desc})")
    liq.to_csv(os.path.join(PANEL_DIR, "liquidity.csv"), encoding="utf-8-sig")
    log(f"流动性分层: {int(liq['liquid'].sum())}/{len(liq)} 个品种通过 "
        f"(中位成交量 >= {MIN_MEDIAN_VOLUME:,} 手)")
    log("  被排除: " + ", ".join(liq.index[~liq["liquid"]].tolist()))

    log("面板构建完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())

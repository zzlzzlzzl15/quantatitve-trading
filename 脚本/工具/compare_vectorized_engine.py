"""向量化引擎修复前后对比: 同一份真实 LightGBM 信号 + 同一份 qlib 价格.

背景(见 BACKTEST_AUDIT.md 2.7): 全项目统一口径为
    因子数据日 T  ->  T+1 收盘成交  ->  持仓吃到 bar [T+1, T+2]
向量化引擎修复前有三处口径缺陷:
    1) 停牌判定用 ffill 之后的 isna()  ->  中途停牌股被误判可交易
    2) 收益序列按"决策日"标注, 末日收益恒为 0(边界丢失)
    3) 首行换手被 fillna(0) 吞掉 ->  初始建仓成本未计
    4) report["return"] 记净收益, 与 qlib 的毛收益口径不一致

旧引擎从 git 取: `git show HEAD:backend/shared/vectorized_backtest/engine.py`
(HEAD = 修复前的最后一次提交), 因此对比的是"仓库里真实存在过的旧代码",
不是手工复制的近似实现.

用法:
    .venv/bin/python 脚本/工具/compare_vectorized_engine.py
    .venv/bin/python 脚本/工具/compare_vectorized_engine.py --topk 30 --old-engine /tmp/engine_old.py
"""

from pathlib import Path
import argparse
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import PROJECT
QM = os.path.join(PROJECT, "external", "QuantMind")
BACKEND = os.path.join(QM, "backend")
QLIB_DIR = os.path.expanduser("~/.qlib/qlib_data/cn_data_akshare")
NEW_ENGINE = os.path.join(BACKEND, "shared", "vectorized_backtest", "engine.py")
OLD_ENGINE_GIT_PATH = "backend/shared/vectorized_backtest/engine.py"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 旧引擎


def fetch_old_engine(dest: str) -> str:
    """从 git HEAD 取出修复前的引擎源码."""
    try:
        out = subprocess.run(
            ["git", "-C", QM, "show", f"HEAD:{OLD_ENGINE_GIT_PATH}"],
            capture_output=True, text=True, check=True,
        ).stdout
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"无法从 git 取旧引擎({OLD_ENGINE_GIT_PATH}): {e}")
    with open(dest, "w", encoding="utf-8") as f:
        f.write(out)
    return dest


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 数据


def load_signal(path: str) -> pd.DataFrame:
    df = pd.read_pickle(path)
    if isinstance(df, pd.Series):
        df = df.to_frame("score")
    if "score" not in df.columns:
        df.columns = ["score"]
    return df


def load_prices(instruments, start: str, end: str):
    """从 qlib 读 $close / $change, 返回 MultiIndex 长表."""
    import qlib
    from qlib.data import D

    qlib.init(provider_uri=QLIB_DIR, region="cn",
              expression_cache=None, dataset_cache=None)
    df = D.features(instruments, ["$close", "$change"],
                    start_time=start, end_time=end, freq="day")
    df = df.dropna(subset=["$close"], how="all")
    return df


# ---------------------------------------------------------------- 对比


def describe(report: pd.DataFrame, label: str) -> dict:
    """从引擎产出的 report 里抽取关键指标."""
    acct = report["account"].astype(float)
    net = acct.pct_change().dropna()
    cum = acct / acct.iloc[0]
    dd = cum / cum.cummax() - 1.0
    years = max((acct.index[-1] - acct.index[0]).days / 365.25, 0.01)
    ann = float((acct.iloc[-1] / acct.iloc[0]) ** (1 / years) - 1)
    vol = float(net.std(ddof=1) * np.sqrt(252))
    sharpe = ann / vol if vol > 0 else float("nan")
    cost = report["cost"].astype(float)
    return {
        "label": label,
        "n": len(acct),
        "ann_ret": ann,
        "ann_vol": vol,
        "sharpe": sharpe,
        "mdd": float(dd.min()),
        "total_ret": float(acct.iloc[-1] / acct.iloc[0] - 1),
        "末日收益": float(net.iloc[-1]) if len(net) else float("nan"),
        "首日成本": float(cost.iloc[0]),
        "总成本": float(cost.sum()),
        "return列口径": "毛" if abs(float(report['return'].iloc[-1]) -
                                 float(net.iloc[-1])) < 1e-9 else "净/混合",
    }


def main() -> int:
    p = argparse.ArgumentParser(description="向量化引擎修复前后对比")
    p.add_argument("--signal", default="", help="pred.pkl 路径")
    p.add_argument("--old-engine", default="", help="旧引擎源码路径(默认从 git HEAD 取)")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--start", default="2020-01-02")
    p.add_argument("--end", default="2026-11-17")
    p.add_argument("--out", default=os.path.join(PROJECT, "reports",
                                                "vectorized_engine_compare.csv"))
    args = p.parse_args()

    # --- 信号 ---
    sig_path = args.signal
    if not sig_path:
        import glob
        cands = sorted(glob.glob(os.path.join(PROJECT, "mlruns", "*", "*",
                                             "artifacts", "pred.pkl")),
                       key=os.path.getmtime, reverse=True)
        if not cands:
            raise SystemExit("找不到 pred.pkl, 请用 --signal 指定")
        sig_path = cands[0]
    log(f"信号: {os.path.relpath(sig_path, PROJECT)}")
    signals = load_signal(sig_path)
    instruments = sorted(signals.index.get_level_values("instrument").unique())
    log(f"  股票数={len(instruments)}  记录数={len(signals)}  "
        f"区间={signals.index.get_level_values('datetime').min().date()} ~ "
        f"{signals.index.get_level_values('datetime').max().date()}")

    # --- 价格 ---
    log("读取 qlib 价格 ...")
    prices = load_prices(instruments, args.start, args.end)
    log(f"  价格记录数={len(prices)}  区间={prices.index.get_level_values('datetime').min().date()} ~ "
        f"{prices.index.get_level_values('datetime').max().date()}")

    # --- 模拟信号层滞后(QuantMind 的 _lag_signal_frame: 因子日 T -> 生效日 T+1) ---
    # 必须用**交易日历**而不是自然日: 自然日 +1 会让周五的因子落到周六(非交易日)
    # 而被丢掉, 且周一的因子要等 3 天才生效 —— 与真实链路(修复后的 _lag_signal_frame
    # 用 D.calendar() 映射)不符.
    import qlib.data as _qdata

    cal = pd.DatetimeIndex(pd.to_datetime(_qdata.D.calendar(freq="day"))).normalize()
    sig = signals.copy()
    dates = pd.DatetimeIndex(sig.index.get_level_values("datetime")).normalize()
    pos = np.asarray(cal.searchsorted(dates, side="right")) - 1
    tgt = pos + 1
    ok = (pos >= 0) & (tgt < len(cal))
    mapped = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    mapped[ok] = cal[tgt[ok]].to_numpy()
    sig.index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex(mapped), sig.index.get_level_values("instrument")],
        names=["datetime", "instrument"],
    )
    sig = sig[sig.index.get_level_values("datetime").notna()].sort_index()
    log(f"信号按交易日历滞后 1 天后区间: "
        f"{sig.index.get_level_values('datetime').min().date()} ~ "
        f"{sig.index.get_level_values('datetime').max().date()} "
        f"(丢弃非交易日映射 {int((~ok).sum())} 条)")

    # --- 引擎 ---
    sys.path.insert(0, QM)
    old_path = args.old_engine or fetch_old_engine("/tmp/engine_old_compare.py")
    old_mod = load_module(old_path, "engine_old_compare")
    new_mod = load_module(NEW_ENGINE, "engine_new_compare")

    cfg_old = old_mod.VectorizedBacktestConfig(topk=args.topk)
    cfg_new = new_mod.VectorizedBacktestConfig(topk=args.topk)

    log("跑旧引擎 ...")
    r_old = old_mod.VectorizedBacktestEngine(cfg_old).run_backtest(sig, prices)
    log("跑新引擎 ...")
    r_new = new_mod.VectorizedBacktestEngine(cfg_new).run_backtest(sig, prices)

    if not (r_old.success and r_new.success):
        raise SystemExit(f"引擎失败: old={r_old.error_message} new={r_new.error_message}")

    rep_old = r_old.portfolio_dict["report"]
    rep_new = r_new.portfolio_dict["report"]

    d_old = describe(rep_old, "旧引擎(HEAD)")
    d_new = describe(rep_new, "新引擎(修复后)")

    # --- 停牌延续诊断: 复牌跳空是否体现在收益里 ---
    def suspended_stats(report, prices):
        pw = prices["$close"].unstack(level="instrument").reindex(
            report.index).ffill()
        raw = prices["$close"].unstack(level="instrument").reindex(report.index)
        susp = raw.isna()
        # 停牌股"未被剔除"的程度: 组合收益日里, 停牌股占比高的天数
        return float(susp.sum().sum()), int(susp.any(axis=1).sum())

    n_susp, n_days = suspended_stats(rep_new, prices)
    log(f"停牌单元格={n_susp}  含停牌股的天数={n_days}")

    # --- 差异明细: 逐日净收益 ---
    net_old = rep_old["account"].astype(float).pct_change().fillna(0.0)
    net_new = rep_new["account"].astype(float).pct_change().fillna(0.0)
    diff = (net_new - net_old)
    log("")
    log(f"逐日净收益差异: 均值={diff.mean():.3e} 标准差={diff.std():.3e} "
        f"最大正={diff.max():.3e} 最大负={diff.min():.3e} "
        f"符号翻转天数={(np.sign(diff) != 0).sum()}")

    # --- 尾部边界检查 ---
    log("")
    log("尾部边界:")
    log(f"  旧引擎末日净收益 = {net_old.iloc[-1]:.3e} (修复前恒为 0)")
    log(f"  新引擎末日净收益 = {net_new.iloc[-1]:.3e}")
    log(f"  旧引擎首日成本   = {rep_old['cost'].astype(float).iloc[0]:.4f} (修复前漏计)")
    log(f"  新引擎首日成本   = {rep_new['cost'].astype(float).iloc[0]:.4f}")

    # --- 输出 ---
    df = pd.DataFrame([d_old, d_new])
    log("")
    log(df.to_string(index=False))
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    log(f"\n输出 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

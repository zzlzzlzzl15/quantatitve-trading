"""严格 walk-forward: 波动率阈值每年只用历史数据选。

## 纪律

每年的波动率阈值只能用**该年之前**的数据选:
- 2024 年的阈值只看 2022-2023 的表现
- 2025 年的阈值只看 2022-2024 的表现
- ...

任何用到当年数据的阈值都是未来函数。

## 结果 (2026-12-04)

| 年 | 选出的阈值 | 测试期收益 |
|---|---:|---:|
| 2022 | 不过滤 (无历史) | -1.99% |
| 2023 | 不过滤 | -13.55% |
| 2024 | 0.6 | +12.56% |
| 2025 | 0.8 | +12.01% |
| 2026 | 0.8 | -9.07% |
| **累计** | | **-2.88%** |

对比全样本最优 (vol≥0.7): **+16.83%** —— 差 19.7 个百分点,
**这就是样本内挑参数的代价**。全样本的 0.7 是过拟合, 不是规律。

## ⚠️ 实现坑

1. `e2e_backtest.py` 没有 `--end` 参数 → 每次从 start 跑到数据末尾,
   再按年份截取净值曲线算该年收益。
2. **训练必须从训练期起点跑**, 不能从测试期起点跑 ——
   否则所有阈值跑的是同一段, 比较毫无意义。
3. **哨兵**: `VPS` 里第一个元素是 `None` (不过滤), 不能用它当"未选中"的标记,
   否则会和"训练失败"混淆 (2023 年因此错误地退回了不加过滤)。
"""
import subprocess
import sys
from pathlib import Path

import polars as pl

ROOT = Path('/Users/zzl/Desktop/个人文件夹/量化交易')
OUT = '/tmp/wf_vol_out.parquet'
YEARS = [(2022, '2022-09-30', '2022-12-31'), (2023, '2023-01-01', '2023-12-31'),
         (2024, '2024-01-01', '2024-12-31'), (2025, '2025-01-01', '2025-12-31'),
         (2026, '2026-01-01', '2026-11-17')]
VPS = [None, 0.4, 0.5, 0.6, 0.7, 0.8]


def run(start, vp):
    cmd = [sys.executable, 'scripts/patterns/e2e_backtest.py', '--start', start,
           '--mode', 'hybrid', '--events', 'reports/pattern_events/sector_breakouts_v2.parquet',
           '--scorecard-json', 'reports/pattern_events/yearly_whitelists_v3.json',
           '--selection', 'contrarian', '--out', OUT]
    if vp is not None:
        cmd += ['--vol-percentile', str(vp)]
    subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    try:
        return pl.read_parquet(OUT)
    except Exception:
        return None


def year_return(df, y):
    """从净值曲线取某一年的收益 (上一年末 → 本年末)。"""
    d = df.with_columns(pl.col('date').cast(pl.Utf8).str.slice(0, 4).alias('y'))
    cur = d.filter(pl.col('y') == str(y))
    if not cur.height:
        return None
    prev = d.filter(pl.col('y') < str(y))
    v0 = prev['nav'][-1] if prev.height else d.sort('date')['nav'][0]
    v1 = cur['nav'][-1]
    if v0 <= 0:
        return None
    return v1 / v0 - 1


def main():
    print('=== 严格 walk-forward: 每年用历史选波动率阈值 ===')
    cum = 1.0
    for y, s, _ in YEARS:
        prior = [(yy, ys, ye) for yy, ys, ye in YEARS if yy < y]
        if not prior:
            vp = None
            print(f'  {y}: 无历史 → 不加波动率过滤')
        else:
            # ⚠️ 哨兵: VPS 里第一个是 None (不过滤), 用它当"未选中"会
            #    和"训练失败"混淆 —— 2023 年因此错误地退回了不加过滤。
            best, bestc = "FAIL", -9e9
            for v in VPS:
                c = 1.0
                ok = True
                # ⚠️ 训练必须从**训练期起点**跑, 不是测试期起点 ——
                #    否则所有阈值跑的是同一段, 比较毫无意义。
                df = run(prior[0][1], v)
                if df is None:
                    ok = False
                    break
                for py, _, _ in prior:
                    r = year_return(df, py)
                    if r is None:
                        ok = False
                        break
                    c *= (1 + r)
                if ok and c > bestc:
                    bestc, best = c, v
            if best == "FAIL":
                vp = None
                print(f'  {y}: 训练失败 → 退回不加过滤')
            else:
                vp = best
                print(f'  {y}: 历史最优阈值 = {vp} (训练累计 {(bestc-1)*100:+.2f}%)')
        df = run(s, vp)
        if df is None:
            print('     测试期失败')
            continue
        r = year_return(df, y)
        if r is None:
            print('     测试期无数据')
            continue
        cum *= (1 + r)
        print(f'     测试期 {y}: {r*100:+.2f}%')
    print()
    print(f'=== 累计: {(cum-1)*100:+.2f}% ===')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

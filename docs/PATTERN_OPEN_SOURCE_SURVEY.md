# 形态突破方向的开源项目调研（2026-12-03）

> 目的: 为本项目形态引擎 (scripts/patterns/) 寻找可借鉴的成熟实现, 并定位我们的差异化价值。
> 调研方式: GitHub API 检索 + 公开源码研读 (只读, 未运行第三方代码)。

---

## 一、结论先行

**没有现成项目能直接替代我们的实现**, 但有两个项目在**具体方法论**上比我们做得更严谨,
值得借鉴; 我们的差异化在于**"突破确认才是买点"**这个实证结论 —— 这正是所有开源项目都没做的。

| 项目 | Stars | 许可 | 定位 | 对我们的价值 |
|---|---:|---|---|---|
| **BennyThadikaran/stock-pattern** | **421★** | GPL-3.0 | CLI 形态扫描/绘图/回测 | ⭐⭐⭐ **最重要参考**: 3558 行成熟实现, 含 VCP 波动收缩、ABCD 谐波、趋势线生成 |
| **BennyThadikaran/precise-patterns** | 28★ | GPL-3.0 | 事件驱动实时形态库 | ⭐⭐ 多时间框架 + 枢轴事件总线 (架构参考) |
| zeta-zetra/chart_patterns | 131★ | 无 | 几何形态识别 | ⭐ 已借鉴 (几何判定思路) |
| tan-yang/pt-lib | 4★ | GPL-3.0 | 28 种形态库 (含谐波) | ⭐ 在 stock-pattern 基础上扩展了楔形/通道/多顶底/S-R 水平 |
| przemyslawbak/OHLC_Candlestick_Patterns | 40★ | 无 (C#) | 80 种单根蜡烛形态 | ⭐ 判据严格化写法参考 (单根形态, 非多根几何) |
| tradingview / Pine Script 生态 | — | — | 形态脚本库 | ⭐ 概念参考 (未开源 Python) |

---

## 二、重点项目深度分析

### 2.1 stock-pattern (421★) ⭐ 最重要参考

**仓库**: https://github.com/BennyThadikaran/stock-pattern

**结构**:
```
src/utils.py          3558 行 —— 形态识别核心
src/backtest.py        464 行 —— 形态回测 (扫描+可视化+前后视窗)
src/Plotter.py                   —— 图形绘制
src/loaders/                     —— EOD / IEOD 数据加载
tests/                            —— test_is_triangle / test_generate_trend_line / test_get_max_min
```

**形态命名体系** (值得直接借鉴, 一目了然):

| 代码 | 含义 | 代码 | 含义 |
|---|---|---|---|
| `vcpu` / `vcpd` | VCP 上升/下降 (波动收缩) | `dbot` / `dtop` | 双底 / 双顶 |
| `hnsu` / `hnsd` | 头肩顶 / 头肩底 | `trng` | 三角形 |
| `bullflag` / `bearflag` | 牛旗 / 熊旗 | `abcd` | ABCD 谐波 |

**⭐ 最有价值的发现: `find_bullish_vcp` 的实现比我们的更严谨**

VCP (Volatility Contraction Pattern) = **"庄家收集筹码"最贴切的量化形态** ——
价格波动逐级压缩、成交量萎缩, 最后放量突破。

它的实现有三个我们没有的关键设计:

```python
# 1) 五点结构 A-B-C-D-E: 连续 3 段越来越紧的收缩 (不是简单"波动小")
a_idx = pivots["P"].idxmax()      # A: 起点
b_idx = ...idxmin()               # B: 收缩低点
c_idx = ...idxmax()               # C: 反弹高点
d_idx = ...idxmin()               # D: 二次收缩低点 (更紧)
e    = 当前收盘                      # E: 末端

# 2) 收缩度量用「K线实体长度的中位数」, 而非 ATR
avgBarLength = (df_slice["High"] - df_slice["Low"]).median()

# 3) 形态破坏检测: C 被突破 或 D 被跌破 → 形态失效, 重新搜索
if c_idx != df.loc[c_idx:, "Close"].idxmax() or d_idx != df.loc[d_idx:, "Close"].idxmin():
    a_idx, a = c_idx, c   # 以 C 为新起点继续找
    continue
```

**我们的差距与改进方向**:
| 维度 | 我们当前 | stock-pattern | 建议 |
|---|---|---|---|
| 收集特征 | ATR 波动率收缩 | **K线实体中位数收缩** + 多段递减 | 增加"逐级收缩"结构判定 (T1>T2>T3) |
| 形态破坏 | 未显式检测 | C破/D破即失效 | 补充破坏检测, 避免用已失效形态 |
| 突破确认 | ✅ 已有 (颈线+放量) | ❌ 无 | **保持我们的优势** |

### 2.2 precise-patterns (28★) —— 架构参考

**仓库**: https://github.com/BennyThadikaran/precise-patterns (stock-pattern 的作者重构版)

**核心设计: 多时间框架 + 事件驱动**

```python
EODTimeframes = Literal["D", "W", "M", "Q"]   # 日/周/月/季 四级时间框架

class Pivot(TypedDict):
    symbol: str
    type: Literal["high", "low"]
    timeframe: EODTimeframes | int   # 枢轴点自带时间框架
    timestamp: datetime
    price: float
    volume: float
```

- 枢轴点检测用**滑动窗口最小/最大** (单调双端队列, O(n) 而非 O(n²))
- `PatternManager` 按 (symbol, timeframe) 分桶派发 pivot 事件给各形态
- 形态类通过 `on_pivot(pivot, candle)` 钩子响应 —— **新增形态只需继承 BasePattern**

**对我们的启示**:
1. 我们目前形态窗口是**固定 200 根**, stock-pattern 与 precise-patterns 都是**按级别参数化**
   (我们已有 minor/major/grand 三级, 但用的是同一套枢轴参数) → 应让**每一级用不同的枢轴确认窗口**;
2. 枢轴点应携带 timeframe, 使"日线大形态"与"日线小形态"在同一序列中可共存。

### 2.3 pt-lib (4★) —— 形态覆盖面扩展

**仓库**: https://github.com/tan-yang/pt-lib
在 stock-pattern 基础上增加: 楔形 (wedge)、通道 (channel)、多顶多底 (multi-top-bottom)、S-R 水平。
`patterns_extended.py` + `test_extended_patterns.py` 有完整测试。
→ 如果将来要补形态, 这是现成的几何判定参考 (但 GPL-3.0, 需注意许可)。

---

## 三、我们的差异化: 突破确认

**关键事实**: 上述所有项目 (stock-pattern / precise-patterns / pt-lib / zeta-zetra) 的
"backtest" 都只是**扫描 + 画图 + 前后视窗回看**, **没有"形态成立 → 交易 → 绩效"的完整回测**,
更没有对"形态成立日买入" vs "颈线突破日买入"做对比检验。

而这恰恰是我们 v2 的核心结论 (23,487 个突破事件实证):

| 买点 | 5日超额 | 10日超额 | 20日超额 |
|---|---:|---:|---:|
| 形态成立日 (v1) | 负 | 负 | 负 (t=-6.18) |
| **颈线放量突破日 (v2)** | **+0.11% (t=+3.74)** | **+0.09% (t=+2.14)** | -0.01% |

**所以我们的定位是**: 用开源项目的**形态几何判定** (更严谨), 加上我们独有的
**突破确认 + 事件检验 + 无未来数据纪律**, 形成可交易、可回测、可审计的完整链条。

---

## 四、建议采纳的具体改进 (按性价比排序)

| 优先级 | 改进 | 来源 | 工作量 |
|---|---|---|---|
| **P0** | **多级枢轴参数**: minor/major/grand 各用不同的 left/right 窗口 | precise-patterns | 小 (改 pivots 参数化) |
| **P0** | **形态破坏检测**: C点被突破/D点被跌破 → 形态失效 | stock-pattern | 小 |
| **P1** | **VCP 逐级收缩**: 增加"3 段收缩依次变紧"结构判定 | stock-pattern | 中 |
| **P1** | **K线实体中位数收缩**作为收集度指标 (替代/补充 ATR) | stock-pattern | 小 |
| **P2** | 补充楔形/通道形态 | pt-lib | 中 |
| **P3** | 枢轴点携带 timeframe, 支持日/周/月多框架扫描 | precise-patterns | 大 |

---

## 五、许可提醒

| 项目 | 许可 | 能否拷贝代码 |
|---|---|---|
| stock-pattern / precise-patterns / pt-lib | **GPL-3.0** | ❌ 不可直接拷贝进本项目 (会传染); **仅借鉴算法思路** |
| zeta-zetra/chart_patterns | 无许可证 | ❌ 不可拷贝; 仅借鉴思路 (我们已如此) |
| przemyslawbak/OHLC_Candlestick_Patterns | 无 (C#) | ❌ 不拷贝 |
| pandas-ta-classic / TA-Lib | MIT / BSD | ✅ 可直接依赖 (单根蜡烛形态) |

**本项目所有形态代码均为自行实现**, 许可证干净。

---

## 六、复现调研的命令

```bash
# 项目检索
curl -s "https://api.github.com/search/repositories?q=chart+pattern+detection+python&sort=stars&per_page=6"

# 仓库结构
curl -s "https://api.github.com/repos/BennyThadikaran/stock-pattern/git/trees/main?recursive=1"

# 源码研读 (只读)
curl -sL "https://raw.githubusercontent.com/BennyThadikaran/stock-pattern/main/src/utils.py"
```

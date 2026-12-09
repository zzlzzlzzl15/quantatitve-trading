# 形态识别总目录

## 设计原则: 几何对称, 用法不对称

**一个几何形态只需一套检测器** —— 顶部形态是底部形态的 180° 旋转:
把价格序列上下翻转, 底部形态的全部判据(极值点类型、颈线位置、突破方向)
自动映射成顶部形态。

**只有"怎么用"才分方向**:

| 资产类别 | 底部形态 | 顶部形态 |
|---|---|---|
| **股票 / ETF** | 买入信号 | **回避信号**(不能做空) |
| **期货 / 期权** | 买入信号 | **卖出信号** |

股票只能做多(A 股融资融券门槛 50 万, 10 万本金做不了), 所以顶部形态
在股票上只能当"减仓/不碰", 在期货上才是真正的做空信号。

---

## 形态总表: 16 种已注册

### 底部反转 (做多候选) — 8 种

| # | 形态键 | 中文名 | 检测器 | 级别 | 状态 |
|---|---|---|---|---|---|
| B1 | `double_bottom` | 双底 (W底) | `double.py` | minor/major/grand | ✅ |
| B2 | `triple_bottom` | 三尊底 | `triple.py` | minor/major | ✅ |
| B3 | `head_shoulder_bottom` | 头肩底 | `head_shoulder.py` | — | ✅ 刚修复 0 事件 bug |
| B4 | `cup_handle` | 杯状带柄 | `cup_handle.py` | minor/major | ✅ (t=-4.06 显著负) |
| B5 | `rounding_bottom` | 圆弧底 | `latent.py` | minor | ✅ 未进突破扫描 |
| B6 | `latent_bottom` | 潜伏底 | `latent.py` | minor | ✅ 未进突破扫描 |
| B7 | `v_reversal` | V形反转 | `v_reversal.py` | minor | ✅ 本次新建 |
| B8 | `ascending_triangle` | 上升三角形 | `triangles.py` | minor/major | ✅ 本次新建 (中继) |

### 顶部反转 (股票=回避 / 期货=做空) — 8 种

| # | 形态键 | 中文名 | 检测器 | 状态 |
|---|---|---|---|---|
| T1 | `double_top` | 双顶 (M顶) | `double.py` | ✅ |
| T2 | `triple_top` | 三重顶 | `triple.py` | ✅ |
| T3 | `inverse_head_shoulders` | 倒头肩 (反马鞍) | `head_shoulder.py` | ✅ |
| T4 | `rounding_top` | 圆弧顶 | `latent.py` | ✅ 未进突破扫描 |
| T5 | `inverted_v_reversal` | 倒V形反转 | `v_reversal.py` | ✅ 本次新建 |
| T6 | `descending_triangle` | 下降三角形 | `triangles.py` | ✅ 本次新建 (中继) |
| T7 | `falling_wedge` | 下降楔形 | `triangles.py` | ✅ 本次新建 (中继) |
| T8 | `rising_wedge` | 上升楔形 | `triangles.py` | ✅ 本次新建 (中继) |

---

## 待补齐 (检测器未写)

| # | 形态键 | 中文名 | 技术障碍 | 优先级 |
|---|---|---|---|---|
| P1 | `latent_top` | 潜伏顶 | 无 (照 latent.py 镜像) | P2 |
| P2 | `inverted_cup_handle` | 倒杯带柄 | 无 (照 cup_handle.py 镜像) | P2 |
| P3 | `bull_flag` / `bear_flag` | 上升/下降旗形 | 需斜颈线 | P3 |
| P4 | `rectangle` | 矩形整理 | 需斜颈线 | P3 |
| P5 | `ascending_channel` / `descending_channel` | 上升/下降通道 | 需斜颈线 | P4 |

**斜颈线已支持** (`find_breakout(neckline_slope=..., neckline_anchor_idx=...)`),
所以 P3-P5 的技术障碍已解除。

---

## 关键工程特性

### 概率性识别

形态识别是**概率性的**, 可信度由突破日之前的形态几何标定:

| 概念 | 何时确定 | 含义 | 能否用未来数据 |
|---|---|---|---|
| `formed_quality` | **形态形成日** | 形态几何有多漂亮 | ❌ 绝不可以 |
| `quality_components` | 形态形成日 | 分项得分 (如 {"价差对称": 0.82}) | ❌ |
| `confidence` | 校准映射应用时 | 这类形态历史成功概率 | ⚠️ 映射用收益训练, 仅用于筛选/评估 |

### 尺度自适应

固定百分比阈值在不同价位/波动率标的含义完全不同 → 统一改用 ATR 相对尺度:

| 判据 | 阈值 |
|---|---|
| 两极值点高度差上限 | `< 4×ATR` (wide 档 6×) |
| 形态高度下限 | `≥ 0.5×ATR` (wide 档 0.3×) |
| 颈线相对斜率上限 | `0.012` (wide 档 0.020) |

### 级别判定

级别由**枢轴确认窗口**决定, 不是事后按跨度贴标签:

| 级别 | 枢轴 left/right | 形态跨度 | 量度目标倍数 |
|---|---|---|---:|
| minor | 2 / 3 | 10~30 根 | 1.0 |
| major | 3 / 5 | 30~90 根 | 1.0 |
| grand | 5 / 8 | 90~250 根 | 1.25 |

---

## 当前板块层实际产出

| 形态 | scale | 事件数 | H=10 前向 t |
|---|---|---:|---:|
| `double_bottom` | major | 1,819 | **+11.57** |
| `double_bottom` | minor | 1,465 | +2.61 |
| `triple_bottom` | major | 1,275 | +4.58 |
| `double_bottom` | grand | **0** | — |

**只有 3 个组合在产出事件**, 而白名单里的 `double_bottom minor`
(t=+2.61, 最弱) 权重却高于 `major` (t=+11.57) ——
**白名单是结果反推的, 不是形态可靠性**。

---

## 建设顺序

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 修 `head_shoulder_bottom` 判据 + 夹具语义 | ✅ 完成 |
| P1 | V形反转 / 三角形 / 楔形 + 斜颈线引擎 | ✅ 完成 |
| P2 | `latent_top` / `inverted_cup_handle` | 待做 |
| P3 | 旗形 / 矩形 / 通道 (斜颈线已就绪) | 待做 |
| P4 | **识别准确率量化** (标注集 + 召回/精确率) | 🔴 最高优先 |

**P4 是所有下游结论的地基** —— 目前 `double_bottom grand` 0 事件、
`cup_handle` 显著负、`head_shoulder_bottom` 曾 0 事件, 都说明识别本身未验证。

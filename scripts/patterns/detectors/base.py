"""形态检测器公共基类与数据结构。

设计要点
--------
1. **检测器只判定形态, 不含成交与持仓逻辑** (与 TSP `indicators/patterns.py` 口径一致)。
2. **输出三要素**:
   - `found`   : 形态是否成立 (bool)
   - `points`  : 构成形态的关键点 (索引 + 价格), 供可视化与人工复核
   - `quality` : 形态"漂亮程度" 0~1, 用于排序打分
3. **无未来函数**: 检测器的输入是"截至识别日"的窗口数据;
   枢轴点的确认延迟由 `pivots.find_pivots` 统一处理 (confirmed_at = pivot_at + right),
   形态识别日 = 最后一个构成点的 confirmed_at。
4. **形态是状态不是事件**: 同一形态可连续多日成立, 调用方按边沿触发 (False→True) 使用。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PatternHit:
    """一次形态命中记录。"""
    key: str                      # 形态键, 如 "head_shoulder_bottom"
    found: bool = False
    quality: float = 0.0          # 0~1 形态质量分 (几何可信度)
    points: list[dict] = field(default_factory=list)   # [{idx, price, role}]
    neckline: float | None = None # 颈线/关键位价格
    target: float | None = None   # 量度目标 (仅描述, 不进信号)
    scale: str | None = None      # 形态级别: minor / major / grand
    height: float | None = None   # 形态高度 (绝对价格 = 颈线 - 最深点)
    height_pct: float | None = None  # 形态高度 / 颈线
    # ── 可信度分解 (概率性识别的核心) ──
    # quality_components: 组成 quality 的各分项得分, 如
    #   {"价差对称": 0.82, "颈线水平": 0.61, "反弹幅度": 0.74}
    # 用途: (a) 诊断"这个形态哪里不漂亮"; (b) 事后可以研究"哪一分项
    #   真正预测成功率", 而不是只有总分。
    quality_components: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)            # 附加判据数据

    def to_dict(self) -> dict:
        return {
            "key": self.key, "found": self.found, "quality": round(self.quality, 4),
            "points": self.points, "neckline": self.neckline,
            "target": self.target, "meta": self.meta,
        }


# 形态键常量 (与 registry 保持一致)
DOUBLE_BOTTOM = "double_bottom"
DOUBLE_TOP = "double_top"
HEAD_SHOULDER_BOTTOM = "head_shoulder_bottom"
INVERSE_HEAD_SHOULDER = "inverse_head_shoulders"
TRIPLE_BOTTOM = "triple_bottom"
TRIPLE_TOP = "triple_top"
CUP_HANDLE = "cup_handle"
ROUNDING_BOTTOM = "rounding_bottom"
ROUNDING_TOP = "rounding_top"
LATENT_BOTTOM = "latent_bottom"

# ── 中继/延续形态 (三角形 / 楔形) ──
# 特点: 形态本身**没有**反转含义, 表达的是"趋势延续"。
#       几何上都是**两条边收敛**, 但两条边的性质不同:
#       - 三角形: 一条边水平 (持平)、另一条边倾斜 → 突破基准线是**水平**那条;
#       - 楔形  : 两条边都倾斜 → 突破基准线是**收敛方向**的那条。
#       因此识别必须用**斜线拟合**, 而突破判定可以用水平或斜颈线。
ASCENDING_TRIANGLE = "ascending_triangle"      # 上升三角形: 高点持平 + 低点抬高
DESCENDING_TRIANGLE = "descending_triangle"    # 下降三角形: 低点持平 + 高点降低
RISING_WEDGE = "rising_wedge"                  # 上升楔形: 高低点都抬升, 但高点斜率更小 (收敛)
FALLING_WEDGE = "falling_wedge"                # 下降楔形: 高低点都降低, 但高点斜率更大 (收敛)
V_REVERSAL = "v_reversal"
INVERTED_V_REVERSAL = "inverted_v_reversal"

# ── 三根 K 线形态 (蜡烛图形态) ──
# 特点: 不依赖枢轴点, 只看最后 2~3 根 K 线的实体/影线几何;
#       级别天然为 minor (三根形态)。

# 形态方向: "bottom" = 底部反转(做多候选), "top" = 顶部反转(回避/减仓)
#
# ⚠️ 中继形态 (三角形/楔形) 的方向语义 —— 刻意选择, 不是疏漏:
#   中继形态的**本质是趋势延续, 方向中立** —— 上升三角形既可能出现在上涨趋势
#   中途 (向上突破=延续), 也可能出现在下跌趋势末端的反弹中 (向下破位=反转失败)。
#   本框架的 DIRECTION 只有 bottom/top 两个取值, 且下游 (backtest_breakouts /
#   registry) 把它当作"突破方向"来用: bottom = 向上突破才成立, top = 向下突破。
#   因此这里把中继形态映射到**突破方向**而非"反转方向**:
#     ascending_triangle / rising_wedge   → "bottom" (向上突破 = 看多)
#     descending_triangle / falling_wedge  → "top"   (向下突破 = 看空)
#   这与"中继形态趋势中立"存在**语义张力**: DIRECTION 一旦被解读为反转方向,
#   中继形态就会读错 (上升三角形被当成底部反转)。因此:
#     1. 上层使用该字段时应理解为 "突破方向" 而非 "反转方向";
#     2. 上升楔形在经典分析里通常被视为**顶部反转/走弱**信号 (下轨跌破才做空),
#        本框架把它记为 "bottom" 是因为突破基准线取**下轨支撑线**时,
#        成立条件是"向上突破", 语义上对应"向上突破 = 楔形失效/继续上涨"。
#        若改用上轨做空, 需另配 key, 不要靠改 DIRECTION 表达。
DIRECTION = {
    DOUBLE_BOTTOM: "bottom", DOUBLE_TOP: "top",
    HEAD_SHOULDER_BOTTOM: "bottom", INVERSE_HEAD_SHOULDER: "top",
    TRIPLE_BOTTOM: "bottom", TRIPLE_TOP: "top",
    CUP_HANDLE: "bottom", ROUNDING_BOTTOM: "bottom", ROUNDING_TOP: "top",
    LATENT_BOTTOM: "bottom",
    V_REVERSAL: "bottom", INVERTED_V_REVERSAL: "top",
    # 三根 K 线形态
    # 中继形态 (语义为**突破方向**, 见上方注释)
    ASCENDING_TRIANGLE: "bottom", DESCENDING_TRIANGLE: "top",
    RISING_WEDGE: "bottom", FALLING_WEDGE: "top",
}

# 形态中文名 (与 TSP 因子注册表风格一致)
NAMES = {
    DOUBLE_BOTTOM: "双底",
    DOUBLE_TOP: "双顶",
    HEAD_SHOULDER_BOTTOM: "头肩底",
    INVERSE_HEAD_SHOULDER: "倒头肩(反马鞍)",
    TRIPLE_BOTTOM: "三尊底",
    TRIPLE_TOP: "三重顶",
    CUP_HANDLE: "杯状带柄",
    ROUNDING_BOTTOM: "圆弧底",
    ROUNDING_TOP: "圆弧顶",
    LATENT_BOTTOM: "潜伏底",
    V_REVERSAL: "V形反转",
    INVERTED_V_REVERSAL: "倒V形反转",
    # 三根 K 线形态
    # 中继形态
    ASCENDING_TRIANGLE: "上升三角形",
    DESCENDING_TRIANGLE: "下降三角形",
    RISING_WEDGE: "上升楔形",
    FALLING_WEDGE: "下降楔形",
}


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def score_similarity(value: float, best: float, worst: float) -> float:
    """把一个"越大越好"的指标映射到 0~1 (在 [worst, best] 区间线性插值)。"""
    if best <= worst:
        return 0.0
    return _clip01((value - worst) / (best - worst))


def score_inverse(value: float, best: float, worst: float) -> float:
    """把一个"越小越好"的指标映射到 0~1。"""
    if best <= worst:
        return 0.0
    return _clip01((best - value) / (best - worst))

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
    quality: float = 0.0          # 0~1 形态质量分
    points: list[dict] = field(default_factory=list)   # [{idx, price, role}]
    neckline: float | None = None # 颈线/关键位价格
    target: float | None = None   # 量度目标 (仅描述, 不进信号)
    scale: str | None = None      # 形态级别: minor / major / grand
    height: float | None = None   # 形态高度 (绝对价格 = 颈线 - 最深点)
    height_pct: float | None = None  # 形态高度 / 颈线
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

# 形态方向: "bottom" = 底部反转(做多候选), "top" = 顶部反转(回避/减仓)
DIRECTION = {
    DOUBLE_BOTTOM: "bottom", DOUBLE_TOP: "top",
    HEAD_SHOULDER_BOTTOM: "bottom", INVERSE_HEAD_SHOULDER: "top",
    TRIPLE_BOTTOM: "bottom", TRIPLE_TOP: "top",
    CUP_HANDLE: "bottom", ROUNDING_BOTTOM: "bottom", ROUNDING_TOP: "top",
    LATENT_BOTTOM: "bottom",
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

"""检测器参数档位 (profile) —— 把「召回层」的宽松程度做成可切换的档。

## 为什么要有档位

形态策略的典型做法是**两段式**:

1. **召回层**: 用**宽松**的几何判据把候选形态尽量多捞出来 (高召回);
2. **精排层**: 再用打分/筛选把真正有 alpha 的挑出来。

本仓库 v1 的做法是「一条判据走到底」—— 判据本身又严又少,
结果 17 个 (形态 × 级别) 组合里 17 个都不可靠 (docs/SHAPE_SCORE_POSITION_SIZING.md §2)。

v2 把它拆开: 召回层放宽 (`wide` 档), 精排层交给检索/评分。
**两个档位并存, 不覆盖** —— v1 的 `default` 档保持原样, v1 的结论可复现。

## 档位对照

| 参数 | `default` (v1) | `wide` (v2 召回层) | 方向 |
|---|---:|---:|---|
| `price_tol` 两极值价差 | 0.05 | 0.08 | 放宽 |
| `min_rebound` 中间反弹幅度 | 0.08 | 0.05 | 放宽 |
| `max_neckline_slope` 颈线相对斜率 | 0.012 | 0.020 | 放宽 |
| `atr_mult_max` 两极值高度差上限 | 4.0 ATR | 6.0 ATR | 放宽 |
| `atr_mult_min` 两极值高度差下限 | 0.5 ATR | 0.3 ATR | 放宽 |
| 头肩 `min_depth` | 0.08 | 0.06 | 放宽 |
| 头肩 `symmetry_tol` 两肩不对称容忍 | 0.25 | 0.32 | 放宽 |
| 杯柄 `arc_r2` 圆弧拟合优度 | 0.75 | 0.65 | 放宽 |
| 杯柄 `min_depth` | 0.10 | 0.07 | 放宽 |
| 杯柄 `handle_min` 柄部最小幅度 | 0.03 | 0.02 | 放宽 |

**所有档位只改几何判据的松紧, 不改任何时序逻辑** ——
枢轴确认滞后 (`confirmed_at`)、突破确认 (收盘破颈线)、形态失效检查全部照旧,
所以「宽松」不会引入未来函数。
"""
from __future__ import annotations

# v1 口径 —— 空字典表示"用检测器自己的默认值", 保证 v1 结果逐字可复现
DEFAULT_PROFILE: dict[str, dict] = {
    "default": {},
}

# v2 召回层 —— 宽松几何, 高召回
WIDE_PROFILE: dict[str, dict] = {
    "wide": {
        "double_bottom": dict(price_tol=0.08, min_rebound=0.05,
                              max_neckline_slope=0.020,
                              atr_mult_max=6.0, atr_mult_min=0.3),
        "double_top": dict(price_tol=0.08, min_rebound=0.05,
                           max_neckline_slope=0.020,
                           atr_mult_max=6.0, atr_mult_min=0.3),
        "triple_bottom": dict(price_tol=0.08, min_rebound=0.05,
                               max_neckline_slope=0.020),
        "triple_top": dict(price_tol=0.08, min_rebound=0.05,
                           max_neckline_slope=0.020),
        "head_shoulder_bottom": dict(min_depth=0.06, symmetry_tol=0.32,
                                     max_neckline_slope=0.020),
        "inverse_head_shoulders": dict(min_depth=0.06, symmetry_tol=0.32,
                                       max_neckline_slope=0.020),
        "cup_handle": dict(min_depth=0.07, arc_r2=0.65, handle_min=0.02),
    },
}

PROFILES: dict[str, dict[str, dict]] = {**DEFAULT_PROFILE, **WIDE_PROFILE}


def get_profile(name: str) -> dict[str, dict]:
    """取某个档位的 (形态 → 覆盖参数) 字典。未知档位报错, 不静默退回默认。"""
    if name not in PROFILES:
        raise ValueError(f"未知档位 {name!r}, 可选: {sorted(PROFILES)}")
    return PROFILES[name]


def params_for(profile: str, key: str) -> dict:
    """取某个档位下某个形态的覆盖参数 (空字典 = 用默认值)。"""
    return dict(get_profile(profile).get(key, {}))

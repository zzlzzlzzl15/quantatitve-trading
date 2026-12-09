"""P3 形态测试: 杯状带柄 / 潜伏底 / 圆弧底。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from quantlab.patterns.detectors.base import CUP_HANDLE, LATENT_BOTTOM, ROUNDING_BOTTOM  # noqa: E402
from quantlab.patterns.detectors.cup_handle import detect_cup_handle  # noqa: E402
from quantlab.patterns.detectors.latent import detect_latent_bottom, detect_rounding  # noqa: E402
from quantlab.patterns.tests import synth  # noqa: E402


def test_cup_handle_detected():
    c, pl, ph = synth.build_cup_handle()
    h, l = synth.with_shadow(c)
    hit = detect_cup_handle(c, h, l, ph, pl)
    assert hit.found, "标准杯状带柄应被检出"
    assert len(hit.points) == 4
    roles = [p["role"] for p in hit.points]
    assert roles == ["左肩", "杯底", "右肩", "柄底"]


def test_cup_handle_depth_constraint():
    """杯太浅 (深度不足) 不应检出。"""
    c, pl, ph = synth.build_cup_handle(cup_depth_pct=0.04)
    h, l = synth.with_shadow(c)
    hit = detect_cup_handle(c, h, l, ph, pl)
    assert not hit.found, "杯深过浅不应检出"


def test_latent_bottom_detected():
    c, _, _ = synth.build_latent_bottom()
    h, l = synth.with_shadow(c)
    # 成交量: 前期大、整理期萎缩、末端放量
    n = len(c)
    vols = [1000.0] * 60 + [300.0] * 60 + [800.0] * 3
    hit = detect_latent_bottom(c, h, l, vols)
    assert hit.found, "标准潜伏底应被检出"
    assert hit.meta["range"] < 0.15
    assert hit.meta["vol_shrink"] < 0.9


def test_latent_bottom_not_detected_without_volume_shrink():
    """整理期量能没有萎缩 → 不是潜伏底 (庄家未收集筹码)。"""
    c, _, _ = synth.build_latent_bottom()
    h, l = synth.with_shadow(c)
    vols = [1000.0] * len(c)   # 量能不萎缩
    hit = detect_latent_bottom(c, h, l, vols)
    assert not hit.found, "量能未萎缩不应判为潜伏底"


def test_latent_bottom_not_detected_on_trend():
    """单边下跌不应判为潜伏底。"""
    c = [float(100 - i) for i in range(140)]
    h, l = synth.with_shadow(c)
    vols = [1000.0] * len(c)
    hit = detect_latent_bottom(c, h, l, vols)
    assert not hit.found, "单边下跌不应判为潜伏底"


def test_rounding_bottom_detected():
    c, _, _ = synth.build_rounding_bottom()
    h, l = synth.with_shadow(c)
    vols = [1000.0] * 120 + [600.0] * 120
    hit = detect_rounding(c, h, l, vols, key=ROUNDING_BOTTOM)
    assert hit.found, "标准圆弧底应被检出"


def test_rounding_bottom_not_detected_on_v_shape():
    """V 形 (非圆弧) 不应判为圆弧底。"""
    c = [100 - abs(70 - i) * 0.6 for i in range(140)]
    h, l = synth.with_shadow(c)
    vols = [1000.0] * len(c)
    hit = detect_rounding(c, h, l, vols, key=ROUNDING_BOTTOM)
    assert not hit.found, "V 形不应判为圆弧底"

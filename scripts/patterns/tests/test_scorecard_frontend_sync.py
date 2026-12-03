"""评分卡 (Python) 与 TSP 前端常量的一致性测试。

评分卡的**唯一来源**是 `scripts/patterns/signal_scorecard.py`;
TSP 的「形态扫描」页面 (frontend/src/custom/pattern-scan/Page.tsx) 里
`VERIFIED_BUY` / `VERIFIED_AVOID` 两个常量必须与之一一对应。

任何一侧改动后忘记改另一侧, 面板就会展示错误的「已验证」标记 —— 这个测试
就是用来拦住那种漂移的。

运行:
  .venv/bin/python -m pytest scripts/patterns/tests/test_scorecard_frontend_sync.py -q
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.patterns.detectors.base import NAMES  # noqa: E402
from scripts.patterns.signal_scorecard import (  # noqa: E402
    AVOID_SIGNALS,
    INVALID_SIGNALS,
    VALID_BUY_SIGNALS,
)

ROOT = Path(__file__).resolve().parents[3]
PAGE_TSX = ROOT / "external" / "tick-stock-panel" / "frontend" / "src" / "custom" / "pattern-scan" / "Page.tsx"


def _extract_set(source: str, name: str) -> set[str]:
    """从 TS 源码里抽出 `const NAME = new Set([...])` 的元素集合。"""
    m = re.search(rf"const\s+{name}\s*=\s*new Set\(\[(.*?)\]\)", source, re.S)
    assert m, f"Page.tsx 里找不到 {name} 的定义"
    return set(re.findall(r"'([^']+)'", m.group(1)))


def _page_source() -> str:
    assert PAGE_TSX.is_file(), f"找不到 {PAGE_TSX}"
    return PAGE_TSX.read_text(encoding="utf-8")


def _expected_keys(pairs) -> set[str]:
    """(形态英文名, 级别) → TS 里用的「中文形态|级别」键。"""
    return {f"{NAMES[p]}|{s}" for p, s in pairs}


def test_page_exists():
    assert PAGE_TSX.is_file()


def test_verified_buy_matches_scorecard():
    page = _extract_set(_page_source(), "VERIFIED_BUY")
    assert page == _expected_keys(VALID_BUY_SIGNALS.keys()), (
        "前端 VERIFIED_BUY 与 signal_scorecard.VALID_BUY_SIGNALS 不一致:\n"
        f"  前端多/少: {page ^ _expected_keys(VALID_BUY_SIGNALS.keys())}"
    )


def test_verified_avoid_matches_scorecard():
    page = _extract_set(_page_source(), "VERIFIED_AVOID")
    expected = _expected_keys(AVOID_SIGNALS)
    assert page == expected, (
        "前端 VERIFIED_AVOID 与 signal_scorecard.AVOID_SIGNALS 不一致:\n"
        f"  前端多/少: {page ^ expected}"
    )


def test_invalid_signals_not_marked_as_verified():
    """无效组合绝不能出现在「已验证」集合里。"""
    page = _extract_set(_page_source(), "VERIFIED_BUY") | _extract_set(_page_source(), "VERIFIED_AVOID")
    invalid = _expected_keys(INVALID_SIGNALS.keys())
    overlap = page & invalid
    assert not overlap, f"无效组合被标成已验证: {overlap}"


def test_buy_and_avoid_sets_are_disjoint():
    buy = _extract_set(_page_source(), "VERIFIED_BUY")
    avoid = _extract_set(_page_source(), "VERIFIED_AVOID")
    assert not (buy & avoid), f"同一组合同时出现在买入与回避: {buy & avoid}"


def test_every_pattern_name_is_mapped():
    """所有白名单里的形态英文名都必须能在 NAMES 里查到中文名 (否则前端匹配不到)。"""
    for p, s in list(VALID_BUY_SIGNALS) + list(AVOID_SIGNALS) + list(INVALID_SIGNALS):
        assert p in NAMES, f"形态 {p} 缺少中文名映射"
        assert s in ("minor", "major", "grand"), f"未知级别 {s}"

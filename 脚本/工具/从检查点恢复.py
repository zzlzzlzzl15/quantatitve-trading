#!/usr/bin/env python3
"""从 git 检查点**恢复脚本原文件**, 然后重新应用导入路径改造。

## 为什么这么做

多轮"修复导入"的脚本把文件头越改越乱 (docstring 被截断、import 散落)。
继续打补丁只会更糟。正确做法是:

  1. 从检查点 `dd2884e` 取出**原始文件** (docstring、注释、结构都完好)
  2. 重新应用**唯一必要**的改造:
     - 路径引用替换 (scripts.patterns.X → quantlab.patterns.X)
     - ROOT 计算统一 (→ `from 路径配置 import ROOT` + sys.path.insert)
     - 目录路径引用 (脚本/形态与突破/ → 脚本/形态与突破/ 等)

第 3 步的改造用**正则精确匹配整行**, 不做任何"插入"操作 ——
这样不可能破坏 docstring 或 import 顺序。

## 用法

    .venv/bin/python 脚本/工具/从检查点恢复.py --apply
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CKPT = "dd2884e"

# 新目录 → 旧目录
DIR_MAP = {
    "形态与突破": "patterns",
    "期货": None,        # 原来在 脚本/工具/ 根
    "机器学习": None,
    "数据获取": None,
    "工具": None,
}


def old_path(new_rel: Path) -> str | None:
    parts = list(new_rel.parts)
    top = parts[0]
    rest = parts[1:]
    if top == "形态与突破":
        return "脚本/形态与突破/" + "/".join(rest)
    return "脚本/工具/" + "/".join(rest)


def transform(text: str, depth: int) -> str:
    """对原始文件内容做导入路径改造 (只做整行/整词替换)。"""
    # 1. 包路径
    text = re.sub(r"(?<![\w.])scripts\.patterns\.detectors(?![\w])",
                  "quantlab.patterns.detectors", text)
    text = re.sub(r"(?<![\w.])scripts\.patterns\.tests(?![\w])",
                  "quantlab.patterns.tests", text)
    text = re.sub(r"(?<![\w.])scripts\.patterns(?![\w])",
                  "quantlab.patterns", text)
    for mod, pkg in (("futures_signals", "quantlab.futures.futures_signals"),
                     ("futures_backtest", "quantlab.futures.futures_backtest"),
                     ("futures_stability", "quantlab.futures.futures_stability"),
                     ("market_regime", "quantlab.tools.market_regime"),
                     ("stock_rotation_backtest", "quantlab.tools.stock_rotation_backtest"),
                     ("fetch_futures_data", "quantlab.datahub.fetch_futures_data"),
                     ("build_futures_panel", "quantlab.datahub.build_futures_panel"),
                     ("check_lookahead", "quantlab.tools.check_lookahead")):
        text = re.sub(rf"(?<![\w.])scripts\.{mod}(?![\w])", pkg, text)

    # 2. 兄弟模块 (同一目录) 的裸导入 → quantlab.patterns.X
    #    ⚠️ 相对导入 (`from .. import geometry`) 不能改 ——
    #       它依赖包内的父包关系, 改成绝对路径会破坏 detectors 的结构。
    #       所以先把相对导入**保护起来**, 处理完再还原。
    _rel: list[str] = []

    def _protect_rel(m: re.Match) -> str:
        _rel.append(m.group(0))
        return f"\x00REL{len(_rel) - 1}\x00"

    text = re.sub(r"from\s+\.{1,2}\s+import\s+[\w, ]+",
                  _protect_rel, text)

    # 2a. 跨目录的裸模块导入 (期货/工具/机器学习 之间的)
    CROSS = {
        "futures_signals": "quantlab.futures.futures_signals",
        "futures_backtest": "quantlab.futures.futures_backtest",
        "futures_stability": "quantlab.futures.futures_stability",
        "market_regime": "quantlab.tools.market_regime",
        "stock_rotation_backtest": "quantlab.tools.stock_rotation_backtest",
        "fetch_futures_data": "quantlab.datahub.fetch_futures_data",
        "build_futures_panel": "quantlab.datahub.build_futures_panel",
        "check_lookahead": "quantlab.tools.check_lookahead",
        "import_akshare_to_tsp": "quantlab.tools.import_akshare_to_tsp",
        "run_benchmarks": "quantlab.ml.run_benchmarks",
    }
    for mod, pkg in CROSS.items():
        text = re.sub(rf"(?<![\w.])from {mod} import", f"from {pkg} import", text)
        text = re.sub(rf"(?<![\w.])import {mod}(?![\w])", f"import {pkg}", text)
    # `from patterns.X import` (同目录用旧包名引用)
    text = re.sub(r"(?<![\w.])from patterns\.(\w+) import",
                  r"from quantlab.patterns.\1 import", text)

    for mod in ("signal_scorecard", "walkforward_scorecard", "size_neutral",
                "shape_score_probe", "shape_score", "scan", "pivots",
                "signal_ops", "registry", "retrieval", "geometry",
                "v2_rules", "stock_talib_signals", "stock_signal_scorecard",
                "sector_scorecards", "resonance_talib_final_wf"):
        text = re.sub(rf"(?<![\w.])from {mod} import",
                      f"from quantlab.patterns.{mod} import", text)
        text = re.sub(rf"(?<![\w.])import {mod}(?![\w])",
                      f"import quantlab.patterns.{mod}", text)

    # 修正二次替换: `from quantlab.patterns import quantlab.patterns.X`
    #    → `from quantlab.patterns import X`
    text = re.sub(r"from quantlab\.patterns import quantlab\.patterns\.(\w+)",
                  r"from quantlab.patterns import \1", text)
    text = re.sub(r"from quantlab\.patterns import quantlab\.(\w+)",
                  r"from quantlab.patterns import \1", text)

    # 还原相对导入
    for i, rel in enumerate(_rel):
        text = text.replace(f"\x00REL{i}\x00", rel)

    # 3. 目录路径
    text = text.replace("脚本/形态与突破/", "脚本/形态与突破/")
    text = text.replace("脚本/market_adapter", "脚本/market_adapter")
    text = text.replace('"workflows"', '"配置"')
    text = text.replace('"workflows/', '"配置/')
    text = text.replace('"strategies"', '"策略库"')
    text = text.replace('"strategies/', '"策略库/')

    # 4. ROOT 计算 → 统一走 路径配置
    #    只替换整行, 不插入任何东西 (避免破坏文件头)
    def repl_root(m: re.Match) -> str:
        return f"from 路径配置 import {m.group(1)}"

    text = re.sub(r"^(ROOT|PROJECT)\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[\d+\]\s*$",
                  repl_root, text, flags=re.M)
    text = re.sub(r"^(ROOT|PROJECT)\s*=\s*Path\(__file__\)\.resolve\(\)\.parent\.parent\s*$",
                  repl_root, text, flags=re.M)
    text = re.sub(r"^(ROOT|PROJECT)\s*=\s*os\.path\.dirname\(os\.path\.dirname\("
                  r"os\.path\.abspath\(__file__\)\)\)\s*$",
                  repl_root, text, flags=re.M)

    # 5. 若用了 ROOT/PROJECT, 确保有 sys.path.insert (项目根) 在其之前
    if re.search(r"^from 路径配置 import", text, re.M):
        if not re.search(r"sys\.path\.insert\(0,\s*str\([^)]*__file__", text):
            lines = text.split("\n")
            idx = None
            for i, ln in enumerate(lines):
                if ln.strip().startswith("from 路径配置 import"):
                    idx = i
                    break
            if idx is not None:
                lines[idx:idx] = [
                    f"sys.path.insert(0, str(Path(__file__).resolve().parents[{depth}]))",
                ]
                text = "\n".join(lines)
        # 保证 Path 与 sys 都已导入 (缺一会 NameError)
        lines = text.split("\n")
        need: list[str] = []
        if "from pathlib import Path" not in text:
            need.append("from pathlib import Path")
        if not re.search(r"^import sys\b", text, re.M) and \
                not re.search(r"^import sys as", text, re.M):
            need.append("import sys")
        if need:
            idx = next((i for i, ln in enumerate(lines[:80])
                        if ln.startswith("import ") or ln.startswith("from ")), 0)
            # 插到 import 区最前 (但要在 from __future__ 之后)
            fut = next((i for i, ln in enumerate(lines[:80])
                        if ln.strip().startswith("from __future__")), None)
            if fut is not None:
                idx = fut + 1
            lines[idx:idx] = need
            text = "\n".join(lines)
    return text


def main() -> int:
    dry = "--apply" not in sys.argv
    restored = skipped = 0
    for f in sorted((ROOT / "脚本").rglob("*.py")):
        rel = f.relative_to(ROOT / "脚本")
        op = old_path(rel)
        if not op:
            continue
        r = subprocess.run(["git", "show", f"{CKPT}:{op}"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            skipped += 1
            continue
        depth = len(f.relative_to(ROOT).parts) - 1
        new_text = transform(r.stdout, depth)
        if dry:
            continue
        f.write_text(new_text, encoding="utf-8")
        restored += 1
    print(f"{'预演: ' if dry else ''}恢复并改造 {restored} 个文件, 跳过 {skipped} 个(检查点里没有)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

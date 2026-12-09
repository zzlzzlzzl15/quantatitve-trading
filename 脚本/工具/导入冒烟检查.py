#!/usr/bin/env python3

"""导入冒烟检查 —— 逐个 import 所有脚本, 抓出导入期的错误。

from __future__ import annotations


from pathlib import Path
from 路径配置 import ROOT


## 为什么需要

目录重整 + 导入路径重写涉及 200+ 文件, 光做语法检查不够:
语法正确但 `import` 失败的脚本, 只有真正加载才会暴露。

## 为什么用子进程

有些脚本在**导入期**就会执行代码 (甚至 `sys.exit()`), 直接在主进程 import
会中断整个检查。所以每个模块在**独立子进程**里 import, 互不影响。

用法:
    .venv/bin/python 脚本/工具/导入冒烟检查.py
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

SKIP_DIRS = {"__pycache__", "tests", "market_adapter"}

PROBE = r'''
import sys, json, importlib
sys.path.insert(0, __ROOT__)
name = __NAME__
try:
    importlib.import_module(name)
    print("@@OK@@")
except ModuleNotFoundError as e:
    print("@@FAIL@@" + json.dumps({"kind": "缺依赖", "msg": str(e)}, ensure_ascii=False))
except SyntaxError as e:
    print("@@FAIL@@" + json.dumps({"kind": "语法错误", "msg": str(e)}, ensure_ascii=False))
except SystemExit as e:
    print("@@FAIL@@" + json.dumps({"kind": "导入期退出", "msg": "SystemExit"}, ensure_ascii=False))
except Exception as e:
    print("@@FAIL@@" + json.dumps({"kind": type(e).__name__, "msg": str(e)[:200]}, ensure_ascii=False))
'''


def module_name(f: Path) -> str:
    """把 脚本/形态与突破/x.py → quantlab.patterns.x"""
    rel = f.relative_to(ROOT / "脚本")
    parts = list(rel.parts)
    parts[-1] = parts[-1][:-3]
    head = {
        "形态与突破": "patterns",
        "期货": "futures",
        "机器学习": "ml",
        "数据获取": "datahub",
        "工具": "tools",
    }.get(parts[0])
    if head:
        parts[0] = head
    return "quantlab." + ".".join(parts)


def main() -> int:
    files = []
    for f in sorted((ROOT / "脚本").rglob("*.py")):
        rel = f.relative_to(ROOT / "脚本")
        if any(p in SKIP_DIRS for p in rel.parts):
            continue
        files.append(f)

    ok, fail = [], []
    for f in files:
        name = module_name(f)
        code = (PROBE.replace("__ROOT__", repr(str(ROOT)))
                .replace("__NAME__", repr(name)))
        try:
            r = subprocess.run([sys.executable, "-c", code],
                               capture_output=True, text=True, timeout=180,
                               cwd=str(ROOT))
            out = r.stdout
        except subprocess.TimeoutExpired:
            fail.append((name, "超时", "import 超过 180 秒"))
            continue
        if "@@OK@@" in out:
            ok.append(name)
            continue
        info = {"kind": "未知",
                "msg": (out.strip() or r.stderr.strip())[-200:]}
        for line in out.splitlines():
            if line.startswith("@@FAIL@@"):
                try:
                    info = json.loads(line[8:])
                except json.JSONDecodeError:
                    pass
        fail.append((name, info["kind"], info["msg"]))

    print(f"导入成功: {len(ok)} / {len(files)}")
    if fail:
        print(f"\n失败 {len(fail)} 个:")
        by_kind: dict[str, list] = {}
        for name, kind, msg in fail:
            by_kind.setdefault(kind, []).append((name, msg))
        for kind, items in sorted(by_kind.items()):
            print(f"\n  ── {kind} ({len(items)}) ──")
            for name, msg in items:
                print(f"    {name}")
                print(f"       {msg[:150]}")
    else:
        print("全部通过 ✅")
    return 0 if not fail else 1


if __name__ == "__main__":
    raise SystemExit(main())

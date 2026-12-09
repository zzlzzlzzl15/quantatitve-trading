#!/usr/bin/env python3
"""把残留的 `scripts/xxx.py` 路径引用改成新位置。

## 映射规则

    scripts/patterns/X.py   →  脚本/形态与突破/X.py
    scripts/futures_X.py    →  脚本/期货/futures_X.py
    scripts/market_regime.py → 脚本/工具/market_regime.py
    scripts/X.py (其余)      →  脚本/工具/X.py
    scripts/patterns/        →  脚本/形态与突破/
    scripts/market_adapter   →  脚本/market_adapter
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# 单文件映射
SINGLE = {
    "market_regime.py": "脚本/工具/market_regime.py",
    "futures_backtest.py": "脚本/期货/futures_backtest.py",
    "futures_signals.py": "脚本/期货/futures_signals.py",
    "futures_stability.py": "脚本/期货/futures_stability.py",
}


def rewrite(text: str) -> str:
    # 1. 已知的单文件
    for old, new in SINGLE.items():
        text = text.replace(f"scripts/{old}", new)
    # 2. patterns 子目录
    text = re.sub(r"scripts/patterns/", "脚本/形态与突破/", text)
    # 3. 其余 scripts/*.py → 脚本/工具/
    text = re.sub(r"scripts/(?!patterns/|futures_|market_regime|market_adapter)"
                  r"([A-Za-z0-9_]+\.py)", r"脚本/工具/\1", text)
    # 4. market_adapter
    text = text.replace("scripts/market_adapter", "脚本/market_adapter")
    # 5. 纯目录引用
    text = re.sub(r"(?<![\w/])scripts/(?!patterns|futures|market|工具|形态)",
                  "脚本/工具/", text)
    return text


def main() -> int:
    files = []
    for pat in ("文档/**/*.md", "脚本/**/*.py", "脚本/**/*.sh", "*.md"):
        files.extend(ROOT.glob(pat))
    changed = []
    for f in sorted(set(files)):
        if f.name == "重写脚本路径引用.py":
            continue
        try:
            t = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        nt = rewrite(t)
        if nt != t:
            f.write_text(nt, encoding="utf-8")
            changed.append(str(f.relative_to(ROOT)))
    print(f"重写脚本路径引用: {len(changed)} 个文件")
    for c in changed[:12]:
        print(f"  {c}")
    if len(changed) > 12:
        print(f"  ... 共 {len(changed)} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

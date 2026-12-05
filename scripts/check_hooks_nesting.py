#!/usr/bin/env python3
"""检查 React Hooks 是否被嵌套调用 (防 Invalid hook call)。

## 为什么需要这个

React Hooks **不允许**在另一个 hook 的回调内部、条件分支、循环里调用。
嵌套调用会抛 `Invalid hook call`, 整个组件崩溃 —— 表现为前端"扩展暂时不可用"。

**TypeScript 检查不出这个** (它只查类型), 单元测试也发现不了
(如果组件被 mock 掉)。2026-12-05 实际踩过: `useEffect` 写在了图表创建
effect 的内部, TS 过了、127 个测试全过, 但页面直接崩。

## 算法

用**括号配平**精确追踪每个 hook 调用的作用域:
1. 逐字符扫描 (跳过字符串/模板串/注释), 维护圆括号/方括号/花括号深度
2. 遇到 hook 调用时, 记录它的**参数列表起始深度**
3. 参数列表闭合后, 检查该 hook 的参数里是否出现过"回调体"
   (即 `() =>` 或 `function`) —— 只有回调体内部才可能嵌套 hook
4. 若在某个已确认"进入回调体"的 hook 作用域内又遇到 hook 调用 → 报错

## 用法

    python3 scripts/check_hooks_nesting.py frontend/src
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HOOKS = (
    "useState", "useEffect", "useMemo", "useCallback", "useRef",
    "useLayoutEffect", "useReducer", "useContext", "useImperativeHandle",
    "useDebugValue", "useId", "useTransition", "useDeferredValue",
    "useSyncExternalStore",
)
HOOK_RE = re.compile(r"(?<![A-Za-z0-9_$])(" + "|".join(HOOKS) + r")\s*\(")
ARROW_RE = re.compile(r"=>")
FUNCTION_RE = re.compile(r"\bfunction\b")


def strip_noise(src: str) -> str:
    """把字符串/模板串/注释替换成空格, 保留换行以维持行号。"""
    out = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            out.append("  ")
            i += 2
        elif ch in "\"'`":
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\":
                    out.append("  ")
                    i += 2
                    continue
                if src[i] == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def check_source(src: str) -> list[tuple[int, str, str]]:
    """返回 [(行号, 外层 hook, 内层 hook)]。"""
    clean = strip_noise(src)
    # 预计算行号
    line_of = [1] * (len(clean) + 1)
    ln = 1
    for i, ch in enumerate(clean):
        line_of[i] = ln
        if ch == "\n":
            ln += 1
    line_of[len(clean)] = ln

    problems: list[tuple[int, str, str]] = []
    # 活跃的 hook 回调体: [(hook 名, 起始行, 回调体的花括号深度, 是否已进入花括号体)]
    active: list[dict] = []
    paren = 0
    brace = 0
    bracket = 0

    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]

        # 检查是否在此处开始一个 hook 调用
        m = HOOK_RE.match(clean, i)
        if m:
            name = m.group(1)
            # 是否落在某个"已进入回调体"的 hook 内
            for outer in active:
                if outer["in_body"]:
                    problems.append((line_of[i], outer["name"], name))
                    break
            active.append({
                "name": name,
                "line": line_of[i],
                "paren": paren,
                "brace": brace,
                "bracket": bracket,
                "in_body": False,
                "saw_arrow": False,
                "open_parens": 1,   # 匹配 HOOK_RE 里的 '('
            })
            paren += 1
            i = m.end()
            continue

        # 回调体标记
        if ch == "=" and i + 1 < n and clean[i + 1] == ">":
            for a in active:
                if not a["in_body"] and a["open_parens"] > 0:
                    a["saw_arrow"] = True
            i += 2
            continue
        if FUNCTION_RE.match(clean, i) and (i == 0 or not (clean[i - 1].isalnum() or clean[i - 1] in "_$")):
            for a in active:
                if not a["in_body"] and a["open_parens"] > 0:
                    a["saw_arrow"] = True
            i += len("function")
            continue

        if ch == "(":
            paren += 1
            for a in active:
                a["open_parens"] += 1
        elif ch == ")":
            paren -= 1
            for a in active:
                a["open_parens"] -= 1
            # hook 参数列表闭合 → 出栈
            for a in list(active):
                if a["open_parens"] <= 0 and paren <= a["paren"]:
                    active.remove(a)
        elif ch == "{":
            brace += 1
            for a in active:
                if a["saw_arrow"] and not a["in_body"]:
                    a["in_body"] = True
                    a["body_brace"] = brace
        elif ch == "}":
            brace -= 1
            # 回调体结束 → 出栈
            for a in list(active):
                if a["in_body"] and brace < a.get("body_brace", 0):
                    active.remove(a)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1

        i += 1

    return problems


def check_file(path: Path) -> list[tuple[int, str, str]]:
    try:
        src = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    return check_source(src)


def main() -> int:
    roots = sys.argv[1:] or ["."]
    files: list[Path] = []
    for r in roots:
        p = Path(r)
        if p.is_file():
            files.append(p)
        else:
            files.extend(p.rglob("*.tsx"))
            files.extend(p.rglob("*.ts"))

    total = 0
    checked = 0
    for f in sorted(files):
        if "node_modules" in str(f) or ".test." in f.name:
            continue
        checked += 1
        problems = check_file(f)
        if problems:
            print(f"{f}:")
            for lineno, outer, inner in problems:
                print(f"  L{lineno}: {inner}() 被嵌套在 {outer}() 内部 —— React Hooks 不允许嵌套调用")
            total += len(problems)

    if total:
        print(f"\n❌ 发现 {total} 处 Hooks 嵌套调用")
        return 1
    print(f"✅ 检查 {checked} 个文件, 无 Hooks 嵌套调用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

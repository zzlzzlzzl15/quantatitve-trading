"""quantlab —— 本仓代码的**英文别名包**。

## 目的

目录用中文命名 (`脚本/形态与突破/`) 便于阅读, 但 Python 的 `import` 语句
用中文包名会有工具链兼容问题。因此这里建立一层**英文别名**:

    quantlab.patterns            →  脚本/形态与突破
    quantlab.patterns.detectors  →  脚本/形态与突破/detectors
    quantlab.patterns.tests      →  脚本/形态与突破/tests
    quantlab.futures             →  脚本/期货
    quantlab.tools               →  脚本/工具
    quantlab.ml                  →  脚本/机器学习
    quantlab.datahub             →  脚本/数据获取
    quantlab.market_adapter      →  脚本/market_adapter

代码里统一写:

    from quantlab.patterns.pivots import find_pivots
    from quantlab.patterns.detectors.triangles import detect_triangles
    from quantlab.futures.futures_signals import SignalEngine

好处: 目录再改名, 只需改这一个文件。

## 实现要点 (踩过的坑)

每个别名包必须:
  1. `__path__` 指向真实目录 —— 让子模块能被找到
  2. `__package__` 正确 —— 否则 `from .. import x` 这类**相对导入**会失效
  3. **别名必须保持真实的父子关系** —— `detectors` 是 `patterns` 的子包,
     所以 `from .. import geometry` 里的 `..` 才解析到 `quantlab.patterns`,
     而不是 `quantlab`。这是本模块第一次实现时失败的原因。
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
脚本目录 = ROOT / "脚本"

# 顶层别名 (与 quantlab 平级)
_TOP: dict[str, Path] = {
    "quantlab.patterns": 脚本目录 / "形态与突破",
    "quantlab.futures": 脚本目录 / "期货",
    "quantlab.tools": 脚本目录 / "工具",
    "quantlab.ml": 脚本目录 / "机器学习",
    "quantlab.datahub": 脚本目录 / "数据获取",
    "quantlab.market_adapter": 脚本目录 / "market_adapter",
    "quantlab.tests": 脚本目录 / "形态与突破" / "tests",
}

# 子包别名 (挂在对应顶层别名下)
_SUB: dict[str, str] = {
    "quantlab.patterns.detectors": "detectors",
    "quantlab.patterns.tests": "tests",
}


def _make_alias(alias: str, real: Path) -> types.ModuleType:
    """创建一个指向真实目录的别名包 (不执行其 __init__.py)。"""
    mod = types.ModuleType(alias)
    mod.__path__ = [str(real)]
    mod.__package__ = alias
    mod.__file__ = str(real / "__init__.py")
    spec = importlib.util.spec_from_file_location(
        alias, real / "__init__.py",
        submodule_search_locations=[str(real)])
    if spec is not None:
        mod.__spec__ = spec
    sys.modules[alias] = mod
    return mod


def _exec_init(alias: str, real: Path) -> None:
    """执行别名包的 __init__.py (若有), 让包级初始化生效。"""
    init = real / "__init__.py"
    if not init.exists():
        return
    try:
        spec = importlib.util.spec_from_file_location(
            alias, init, submodule_search_locations=[str(real)])
        if spec is None or spec.loader is None:
            return
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
        module.__path__ = [str(real)]
        module.__package__ = alias
    except Exception:  # noqa: BLE001
        pass


def _register() -> None:
    # 先建顶层别名
    for alias, real in _TOP.items():
        if not real.is_dir():
            continue
        _make_alias(alias, real)
        _exec_init(alias, real)

    # 再建子包别名 (父包必须已存在, 且父包要认得这个子包)
    for alias, sub in _SUB.items():
        parent_alias = alias.rsplit(".", 1)[0]
        parent = sys.modules.get(parent_alias)
        real = 脚本目录 / "形态与突破" / sub
        if parent is None or not real.is_dir():
            continue
        _make_alias(alias, real)
        _exec_init(alias, real)
        # 让父包的 __path__ 也能找到这个子包 (即使真实目录不在父包路径下)
        paths = list(getattr(parent, "__path__", []))
        if str(real) not in paths:
            paths.append(str(real))
            parent.__path__ = paths
        setattr(parent, sub, sys.modules[alias])


_register()

__all__ = list(_TOP) + list(_SUB)

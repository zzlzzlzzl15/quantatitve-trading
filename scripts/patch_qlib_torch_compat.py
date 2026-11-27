"""给 qlib 打 torch 2.7+ 兼容性补丁.

问题: qlib 0.9.7 的 `qlib/contrib/model/pytorch_nn.py` 里判断 torch 版本时用的是
**字符串比较**:

    if str(torch.__version__).split("+", maxsplit=1)[0] <= "2.6.0":   # 传 verbose=True
    else:                                                            # 不传 verbose

torch 2.7 起 `ReduceLROnPlateau.__init__` 移除了 `verbose` 参数, 必须走 else 分支.
但字符串比较下 "2.15.0" <= "2.6.0" 为真(逐字符比 '1' < '6'), 于是 torch 2.15 反而
走进了旧分支, 直接抛:

    TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'

该补丁把版本判断换成数值比较, 并保证幂等(可重复执行).

用法:
    python scripts/patch_qlib_torch_compat.py [--check]
"""

import argparse
import os
import sys

# 旧写法: 字符串比较, "2.15.0" <= "2.6.0" 为真
OLD_COND = 'if str(torch.__version__).split("+", maxsplit=1)[0] <= "2.6.0":'
# 新写法: 数值比较, (2, 15) > (2, 6)
NEW_COND = (
    'if tuple(int(x) for x in str(torch.__version__).split("+", maxsplit=1)[0]'
    '.split(".")[:2] if x.isdigit()) <= (2, 6):'
)

TARGET_REL = os.path.join("contrib", "model", "pytorch_nn.py")


def qlib_root() -> str:
    """定位 site-packages 里的 qlib 目录."""
    try:
        import qlib  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(f"未找到 qlib, 请先激活虚拟环境: {exc}")
    return os.path.dirname(os.path.abspath(qlib.__file__))


def patch_file(path: str, check_only: bool = False) -> str:
    with open(path, encoding="utf-8") as f:
        text = f.read()

    if NEW_COND in text:
        return "already-patched"
    if OLD_COND not in text:
        return "not-found"

    if check_only:
        return "need-patch"

    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(OLD_COND, NEW_COND))
    return "patched"


def main() -> int:
    ap = argparse.ArgumentParser(description="给 qlib 打 torch 2.7+ 兼容补丁")
    ap.add_argument("--check", action="store_true", help="只检查不修改")
    args = ap.parse_args()

    path = os.path.join(qlib_root(), TARGET_REL)
    if not os.path.exists(path):
        raise SystemExit(f"目标文件不存在: {path}")

    state = patch_file(path, check_only=args.check)
    print(f"{path}: {state}")

    if state == "patched":
        print("已将 torch 版本判断由字符串比较改为数值比较")
    elif state == "need-patch":
        print("需要打补丁, 请去掉 --check 重新执行")
    return 0


if __name__ == "__main__":
    sys.exit(main())

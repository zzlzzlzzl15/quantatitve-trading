#!/usr/bin/env python3
"""修复 qlib 0.9.7 在非日频回测(time_per_step != day)时的越界 Bug.

现象: 用 executor.kwargs.time_per_step = week/month/5day 回测时, qlib 在
回测循环的最后一个 step 抛 IndexError:

    File "qlib/backtest/utils.py", line 131, in get_step_time
        return self._calendar[calendar_index], epsilon_change(self._calendar[calendar_index + 1])
    IndexError: index 432 is out of bounds for axis 0 with size 432

原因: get_step_time 取"下一个日历点"作为区间右端点, 但最后一个 step
calendar_index + 1 已越界. 日频回测恰好不会触发(区间右端点落在最后一日之后).

修复: 对 calendar_index + 1 做边界保护, 越界时用最后一个日历点自身代替.
本补丁幂等, 可重复执行.
"""

import os
import re
import sys

TARGET_REL = os.path.join("backtest", "utils.py")
OLD = """        calendar_index = self.start_index + trade_step - shift
        return self._calendar[calendar_index], epsilon_change(self._calendar[calendar_index + 1])"""
NEW = """        calendar_index = self.start_index + trade_step - shift
        # PATCH(calendar-compat): 最后一个 step 时 calendar_index + 1 会越界
        next_index = calendar_index + 1
        if next_index >= len(self._calendar):
            next_index = calendar_index
        return self._calendar[calendar_index], epsilon_change(self._calendar[next_index])"""


def qlib_root() -> str:
    import qlib

    return os.path.dirname(os.path.abspath(qlib.__file__))


def main() -> int:
    target = os.path.join(qlib_root(), TARGET_REL)
    if not os.path.exists(target):
        print(f"not-found: {target}")
        return 1
    with open(target, encoding="utf-8") as f:
        text = f.read()
    if "PATCH(calendar-compat)" in text:
        print("already-patched")
        return 0
    if OLD not in text:
        print("not-found: 目标代码段未匹配(qlib 版本可能不同)")
        return 1
    text = text.replace(OLD, NEW)
    with open(target, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"patched: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

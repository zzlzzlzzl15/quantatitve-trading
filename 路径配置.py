"""项目路径配置 —— **所有脚本的唯一路径来源**。

## 为什么需要这个模块

目录重整前, 每个脚本各自用 `parents[N]` 计算项目根目录, 但 N 各不相同
(根级脚本用 1, `patterns/` 下的用 2)。目录改名后层级一变, 全部失效。

本模块提供唯一入口:

    from 路径配置 import ROOT, PROJECT, 脚本目录, 数据目录, 文档目录, 报告目录

## 用法

在 `脚本/<子目录>/xxx.py` 里:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from 路径配置 import ROOT

或者更稳妥 (不依赖相对层级):

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from 路径配置 import ROOT
"""
from __future__ import annotations

from pathlib import Path

# 本文件位于项目根 → 项目根 = parent
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT  # 兼容旧代码里 PROJECT 的写法
# 常用子目录
脚本目录 = ROOT / "脚本"
数据目录 = ROOT / "data"
报告目录 = ROOT / "reports"
文档目录 = ROOT / "文档"
外部目录 = ROOT / "external"
配置目录 = ROOT / "配置"

# 期货与板块面板
期货面板目录 = 数据目录 / "futures_cn_1d" / "panel"
A股K线目录 = 外部目录 / "tick-stock-panel" / "data" / "kline_daily_enriched"
板块成分目录 = 外部目录 / "tick-stock-panel" / "data" / "sector_constituents"

__all__ = [
    "ROOT", "PROJECT", "脚本目录", "数据目录", "报告目录", "文档目录",
    "外部目录", "配置目录", "期货面板目录", "A股K线目录", "板块成分目录",
]

#!/usr/bin/env python3

"""把所有旧路径字符串替换为新路径。"""

from __future__ import annotations


from pathlib import Path
from 路径配置 import ROOT, PROJECT


#!/usr/bin/env python3
"""目录重整 —— 把文档/脚本整理成中文目录 + 中文文件名。

一次性脚本 (执行完即可归档)。做三件事:
  1. 删除确定无用的文件与目录
  2. 建立中文目录结构, 迁移文件
  3. 重写所有指向旧路径的引用 (文档链接 / 代码里的路径字符串)

用法:
    .venv/bin/python quantlab.tools/工具/重整目录结构.py --dry-run   # 预演
    .venv/bin/python quantlab.tools/工具/重整目录结构.py --apply      # 执行
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------- 删除清单

DELETE_DIRS = [
    "logs", "mlruns", "catboost_info", ".pytest_cache",
    ".tmp_nested_git", ".tmp_tsp_push", "Users", "var",
    "Franz_backtest_system",
]
DELETE_FILES = [
    "double_averages.py", "exercise7.py", "spider data.py",
    "lstm_frame.ipynb", "BACKTEST_REPORT.html",
    ".DS_Store",
]
DELETE_DIRS_EXT = ["external/QuantMind"]

# ---------------------------------------------------------------- 文档映射
# 旧路径 -> 新路径 (相对 ROOT)

DOC_MAP: dict[str, str] = {
    # 00 总纲
    "文档/00_总纲/总策略表.md": "文档/00_总纲/总策略表.md",
    "文档/00_总纲/总路线图.md": "文档/00_总纲/总路线图.md",
    "文档/00_总纲/项目架构.md": "文档/00_总纲/项目架构.md",
    "文档/00_总纲/项目需求.md": "文档/00_总纲/项目需求.md",
    "文档/00_总纲/功能清单.md": "文档/00_总纲/功能清单.md",
    "文档/00_总纲/变更日志.md": "文档/00_总纲/变更日志.md",
    "文档/00_总纲/项目说明.md": "文档/00_总纲/项目说明.md",
    # 01 形态识别
    "文档/01_形态识别/形态目录.md": "文档/01_形态识别/形态目录.md",
    "文档/01_形态识别/形态分类体系.md": "文档/01_形态识别/形态分类体系.md",
    "文档/01_形态识别/形态事件验证.md": "文档/01_形态识别/形态事件验证.md",
    "文档/01_形态识别/形态全量扫描分析.md": "文档/01_形态识别/形态全量扫描分析.md",
    "文档/01_形态识别/开源方案调研.md": "文档/01_形态识别/开源方案调研.md",
    "文档/01_形态识别/阿布量化参考笔记.md": "文档/01_形态识别/阿布量化参考笔记.md",
    "文档/01_形态识别/形态评分与仓位.md": "文档/01_形态识别/形态评分与仓位.md",
    # 02 突破检测
    "文档/02_突破检测/突破检测方法对比.md": "文档/02_突破检测/突破检测方法对比.md",
    "文档/02_突破检测/形态v2方法论.md": "文档/02_突破检测/形态v2方法论.md",
    "文档/02_突破检测/形态v2颈线设计.md": "文档/02_突破检测/形态v2颈线设计.md",
    "文档/02_突破检测/形态v2突破验证.md": "文档/02_突破检测/形态v2突破验证.md",
    "文档/02_突破检测/形态v3滚动验证.md": "文档/02_突破检测/形态v3滚动验证.md",
    # 03 板块策略
    "文档/03_板块策略/板块形态突破策略.md": "文档/03_板块策略/板块形态突破策略.md",
    "文档/03_板块策略/板块突破策略需求.md": "文档/03_板块策略/板块突破策略需求.md",
    "文档/03_板块策略/板块轮动验证.md": "文档/03_板块策略/板块轮动验证.md",
    # 04 期货策略
    "文档/04_期货策略/期货策略设计.md": "文档/04_期货策略/期货策略设计.md",
    "文档/04_期货策略/期货实盘路线.md": "文档/04_期货策略/期货实盘路线.md",
    "文档/04_期货策略/期货前视审计.md": "文档/04_期货策略/期货前视审计.md",
    # 05 股票策略
    "文档/05_股票策略/股票策略候选.md": "文档/05_股票策略/股票策略候选.md",
    "文档/05_股票策略/股票策略最终判决.md": "文档/05_股票策略/股票策略最终判决.md",
    "文档/05_股票策略/股票轮动回测.md": "文档/05_股票策略/股票轮动回测.md",
    "文档/05_股票策略/全仓回测方案盘点.md": "文档/05_股票策略/全仓回测方案盘点.md",
    "文档/05_股票策略/端到端策略验证.md": "文档/05_股票策略/端到端策略验证.md",
    # 06 指数与择时
    "文档/06_指数与择时/指数状态择时验证.md": "文档/06_指数与择时/指数状态择时验证.md",
    "文档/06_指数与择时/状态条件分析.md": "文档/06_指数与择时/状态条件分析.md",
    # 07 机器学习
    "文档/07_机器学习/形态机器学习实验.md": "文档/07_机器学习/形态机器学习实验.md",
    "文档/07_机器学习/日式形态引擎规划.md": "文档/07_机器学习/日式形态引擎规划.md",
    # 08 验证与审计
    "文档/08_验证与审计/验证指南.md": "文档/08_验证与审计/验证指南.md",
    "文档/08_验证与审计/回测审计报告.md": "文档/08_验证与审计/回测审计报告.md",
    "文档/08_验证与审计/分期对比.md": "文档/08_验证与审计/分期对比.md",
    "文档/08_验证与审计/远程运行说明.md": "文档/08_验证与审计/远程运行说明.md",
    # 09 历史归档
    "文档/09_历史归档/目录重整方案.md": "文档/09_历史归档/目录重整方案.md",
}

# docs/策略库/sector_pattern_breakout/ 下的文档
SUB_MAP: dict[str, str] = {
    "文档/03_板块策略/板块形态突破/需求.md": "需求.md",
    "文档/03_板块策略/板块形态突破/实现说明.md": "实现说明.md",
    "文档/03_板块策略/板块形态突破/功能清单.md": "功能清单.md",
    "文档/03_板块策略/板块形态突破/形态标注方案.md": "形态标注方案.md",
    "文档/03_板块策略/板块形态突破/形态识别重做.md": "形态识别重做.md",
    "文档/03_板块策略/板块形态突破/三层共振.md": "三层共振.md",
    "文档/03_板块策略/板块形态突破/共振结果.md": "共振结果.md",
    "文档/03_板块策略/板块形态突破/共振滚动验证.md": "共振滚动验证.md",
    "文档/03_板块策略/板块形态突破/TA-Lib回测2023.md": "TA-Lib回测2023.md",
    "文档/03_板块策略/板块形态突破/TA-Lib板块层.md": "TA-Lib板块层.md",
    "文档/03_板块策略/板块形态突破/四段式策略.md": "四段式策略.md",
    "文档/03_板块策略/板块形态突破/历史回溯2023.md": "历史回溯2023.md",
}

# 脚本目录迁移: 旧 quantlab.tools 子目录 -> 新中文目录
SCRIPT_DIR_MAP: dict[str, str] = {
    "quantlab.tools/patterns": "脚本/形态与突破",
    "quantlab.tools": "脚本/工具",  # 默认落点, 下面再细分
}
# 根级脚本按用途归类
SCRIPT_FILES: dict[str, str] = {
    "脚本/期货/futures_backtest.py": "脚本/期货/futures_backtest.py",
    "脚本/期货/futures_signals.py": "脚本/期货/futures_signals.py",
    "脚本/期货/futures_stability.py": "脚本/期货/futures_stability.py",
    "脚本/数据获取/fetch_futures_data.py": "脚本/数据获取/fetch_futures_data.py",
    "脚本/数据获取/fetch_akshare_data.py": "脚本/数据获取/fetch_akshare_data.py",
    "脚本/数据获取/fetch_index.py": "脚本/数据获取/fetch_index.py",
    "脚本/数据获取/fetch_index_update.py": "脚本/数据获取/fetch_index_update.py",
    "脚本/数据获取/fetch_shfe_history.py": "脚本/数据获取/fetch_shfe_history.py",
    "脚本/数据获取/fetch_financials_to_tsp.py": "脚本/数据获取/fetch_financials_to_tsp.py",
    "脚本/数据获取/build_futures_panel.py": "脚本/数据获取/build_futures_panel.py",
    "脚本/数据获取/build_instrument_pool.py": "脚本/数据获取/build_instrument_pool.py",
    "脚本/数据获取/build_adj_factor.py": "脚本/数据获取/build_adj_factor.py",
    "脚本/机器学习/run_freq_compare.py": "脚本/机器学习/run_freq_compare.py",
    "脚本/机器学习/run_benchmarks.py": "脚本/机器学习/run_benchmarks.py",
    "脚本/工具/gen_report_html.py": "脚本/工具/gen_report_html.py",
    "脚本/工具/gen_period_doc.py": "脚本/工具/gen_period_doc.py",
}

def do_delete(dry: bool) -> list[str]:
    done = []
    for d in DELETE_DIRS + DELETE_DIRS_EXT:
        p = ROOT / d
        if p.exists():
            if dry:
                done.append(f"[预演] 删除目录 {d}")
            else:
                shutil.rmtree(p, ignore_errors=True)
                done.append(f"删除目录 {d}")
    for f in DELETE_FILES:
        p = ROOT / f
        if p.exists():
            if dry:
                done.append(f"[预演] 删除文件 {f}")
            else:
                p.unlink()
                done.append(f"删除文件 {f}")
    return done

def move_file(src_rel: str, dst_rel: str, dry: bool) -> str | None:
    src, dst = ROOT / src_rel, ROOT / dst_rel
    if not src.exists():
        return None
    if dry:
        return f"[预演] {src_rel} → {dst_rel}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return f"{src_rel} → {dst_rel}"

def collect_text_files() -> list[Path]:
    """所有可能含有路径引用的文本文件。

    注意: 重整后脚本已从 `quantlab.tools/` 移到 `脚本/`, 所以两处都要扫。
    """
    out = []
    for pat in ("*.md", "quantlab.tools/**/*.py", "quantlab.tools/**/*.sh", "脚本/**/*.py",
                "脚本/**/*.sh", "*.py", "*.sh", "*.yaml", "*.yml",
                "*.toml", "*.cfg", "*.plist", "配置/*.yaml"):
        out.extend(ROOT.glob(pat))
    # 文档目录 (重整前后两种位置)
    out.extend(ROOT.glob("文档/**/*.md"))
    out.extend(ROOT.glob("docs/**/*.md"))
    return sorted({p for p in out if p.is_file()})

def rewrite_references(dry: bool) -> list[str]:
    # 建立 路径 -> 新路径 的查找表
    table: dict[str, str] = {}
    for old, new in {**DOC_MAP, **SCRIPT_FILES}.items():
        table[old] = new
    for old_name, new_name in SUB_MAP.items():
        table[f"docs/策略库/sector_pattern_breakout/{old_name}"] = \
            f"文档/03_板块策略/板块形态突破/{new_name}"
    # 目录级改名
    table["脚本/形态与突破/"] = "脚本/形态与突破/"
    table["脚本/market_adapter"] = "脚本/market_adapter"
    table["配置/"] = "配置/"
    table["workflows/"] = "配置/"
    table["策略库/"] = "策略库/"
    table["strategies/"] = "策略库/"
    table["docs/策略库/sector_pattern_breakout/"] = "文档/03_板块策略/板块形态突破/"
    # 注意: data/ 与 reports/ **不改名** ——
    #   两者被数百处代码硬编码路径引用, 改名收益为零、风险极高。
    #   用户的"中文命名"要求针对的是"介绍/策略文档", 数据目录是机器产物。
    # 单文件引用 (相对路径写法)
    for old_name, new_name in SUB_MAP.items():
        table[f"./{old_name}"] = f"./{new_name}"
        table[f"../{old_name}"] = f"./{new_name}"
    for old, new in DOC_MAP.items():
        base = Path(old).name
        table[f"./{base}"] = f"./{Path(new).name}"
        table[f"../{base}"] = f"./{Path(new).name}"

    changed = []
    for f in collect_text_files():
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        orig = text
        for old, new in table.items():
            if old in text:
                text = text.replace(old, new)
        if text != orig:
            changed.append(str(f.relative_to(ROOT)))
            if not dry:
                f.write_text(text, encoding="utf-8")
    return changed

def rewrite_root_paths(dry: bool) -> list[str]:
    """把所有脚本的 ROOT 计算统一改成引用 `路径配置` 模块。

    目录重整后各脚本的层级深度变了 (根级 quantlab.tools/x.py 的 parents[1] 变成
    脚本/工具/x.py 的 parents[2])。逐个手改 N 极易漏, 因此统一改为:

        sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
        from 路径配置 import ROOT

    对原本就在 脚本/形态与突破/ (深度 2) 的脚本, parent.parent 同样是 ROOT,
    无需额外处理。
    """
    changed: list[str] = []
    for f in ROOT.glob("脚本/**/*.py"):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        orig = text

        # 情形 1: 已有 parents[N] / parent.parent 形式 → 换成统一 import
        pat_a = re.compile(
            r"^(ROOT|PROJECT)\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[\d+\]\s*$",
            re.M)
        pat_b = re.compile(
            r"^(ROOT|PROJECT)\s*=\s*Path\(__file__\)\.resolve\(\)\.parent\.parent\s*$",
            re.M)
        pat_c = re.compile(
            r"^(ROOT|PROJECT)\s*=\s*os\.path\.dirname\(os\.path\.dirname\("
            r"os\.path\.abspath\(__file__\)\)\)\s*$",
            re.M)

        def repl(m: re.Match) -> str:
            return f"from 路径配置 import {m.group(1)}"

        text = pat_a.sub(repl, text)
        text = pat_b.sub(repl, text)
        text = pat_c.sub(repl, text)

        if text == orig:
            continue

        # 保证 sys.path 里有 脚本/工具 (路径配置.py 所在处)
        if "from 路径配置 import" in text and "sys.path.insert" not in text:
            # 插到 import 区顶部
            lines = text.split("\n")
            insert_at = 0
            for i, ln in enumerate(lines[:40]):
                if ln.startswith("import ") or ln.startswith("from "):
                    insert_at = i + 1
            block = [
                "import sys as _sys",
                "from pathlib import Path as _Path",
                'sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))',
                "",
            ]
            lines[insert_at:insert_at] = block
            text = "\n".join(lines)

        changed.append(str(f.relative_to(ROOT)))
        if not dry:
            f.write_text(text, encoding="utf-8")
    return changed

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    dry = not args.apply

    print("=" * 72)
    print(f"目录重整 —— {'预演' if dry else '执行'}")
    print("=" * 72)

    print("\n【1】删除无用文件")
    for line in do_delete(dry):
        print("  " + line)

    print("\n【2】迁移文档")
    for old, new in DOC_MAP.items():
        line = move_file(old, new, dry)
        if line:
            print("  " + line)

    # docs/策略库/sector_pattern_breakout/*
    sub_dir = ROOT / "docs/策略库/sector_pattern_breakout"
    if sub_dir.exists():
        for old_name, new_name in SUB_MAP.items():
            line = move_file(f"docs/策略库/sector_pattern_breakout/{old_name}",
                             f"文档/03_板块策略/板块形态突破/{new_name}", dry)
            if line:
                print("  " + line)
        if not dry and sub_dir.exists() and not any(sub_dir.iterdir()):
            sub_dir.rmdir()
            print("  删除空目录 docs/策略库/sector_pattern_breakout")

    print("\n【3】迁移脚本")
    # 脚本/形态与突破/* -> 脚本/形态与突破/*
    pat_dir = ROOT / "quantlab.tools/patterns"
    if pat_dir.exists():
        dst = ROOT / "脚本/形态与突破"
        if dry:
            n = len([p for p in pat_dir.rglob("*.py") if "__pycache__" not in str(p)])
            print(f"[预演] 脚本/形态与突破/ ({n} 个 .py) → 脚本/形态与突破/")
        else:
            dst.mkdir(parents=True, exist_ok=True)
            moved = 0
            for p in list(pat_dir.rglob("*")):
                if "__pycache__" in str(p) or not p.is_file():
                    continue
                rel = p.relative_to(pat_dir)
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(target))
                moved += 1
            print(f"  脚本/形态与突破/ → 脚本/形态与突破/ ({moved} 个文件)")

    for old, new in SCRIPT_FILES.items():
        line = move_file(old, new, dry)
        if line:
            print("  " + line)

    # 其余 quantlab.tools/*.py -> 脚本/工具/
    scripts_dir = ROOT / "quantlab.tools"
    if scripts_dir.exists():
        rest = [p for p in scripts_dir.glob("*.py") if p.is_file()]
        if rest:
            dst = ROOT / "脚本/工具"
            if dry:
                print(f"[预演] quantlab.tools/*.py ({len(rest)} 个) → 脚本/工具/")
            else:
                dst.mkdir(parents=True, exist_ok=True)
                for p in rest:
                    shutil.move(str(p), str(dst / p.name))
                print(f"  quantlab.tools/*.py → 脚本/工具/ ({len(rest)} 个文件)")

    # 保留的子目录 (market_adapter 等) 也搬过去
    for sub in list(scripts_dir.iterdir()) if scripts_dir.exists() else []:
        if sub.is_dir() and sub.name not in ("__pycache__", "patterns", "工具"):
            new = ROOT / "脚本" / sub.name
            if dry:
                print(f"[预演] quantlab.tools/{sub.name}/ → 脚本/{sub.name}/")
            else:
                new.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(sub), str(new))
                print(f"  quantlab.tools/{sub.name}/ → 脚本/{sub.name}/")

    # 重整脚本自身挪到 脚本/工具/
    self_src = ROOT / "quantlab.tools" / "工具" / "重整目录结构.py"
    if self_src.exists():
        dst = ROOT / "脚本" / "工具" / "重整目录结构.py"
        if dry:
            print("[预演] quantlab.tools/工具/重整目录结构.py → 脚本/工具/重整目录结构.py")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(self_src), str(dst))
            print("  quantlab.tools/工具/重整目录结构.py → 脚本/工具/重整目录结构.py")
        if (ROOT / "quantlab.tools" / "工具").exists() and not any((ROOT / "quantlab.tools" / "工具").iterdir()):
            (ROOT / "quantlab.tools" / "工具").rmdir()

    # 目录本身改名: docs/ → 文档/, quantlab.tools/ → 脚本/, 配置/ → 配置/, 策略库/ → 策略库/
    print("\n【3b】目录改名")
    for old_d, new_d in (("docs", "文档"), ("quantlab.tools", "脚本"),
                         ("配置", "配置"), ("策略库", "策略库")):
        src_d = ROOT / old_d
        dst_d = ROOT / new_d
        if not src_d.exists():
            continue
        if dst_d.exists():
            continue  # 已改过
        if dry:
            print(f"[预演] {old_d}/ → {new_d}/")
        else:
            shutil.move(str(src_d), str(dst_d))
            print(f"  {old_d}/ → {new_d}/")

    print("\n【4】重写路径引用")
    changed = rewrite_references(dry)
    for c in changed[:40]:
        print(f"  {'[预演] ' if dry else ''}{c}")
    if len(changed) > 40:
        print(f"  ... 共 {len(changed)} 个文件")

    print("\n【5】统一 ROOT 计算 (改为引用 路径配置 模块)")
    root_changed = rewrite_root_paths(dry)
    for c in root_changed[:20]:
        print(f"  {'[预演] ' if dry else ''}{c}")
    if len(root_changed) > 20:
        print(f"  ... 共 {len(root_changed)} 个文件")

    print("\n完成。" if not dry else "\n预演结束 (加 --apply 执行)。")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

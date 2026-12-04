#!/usr/bin/env bash
# 把量化仓库里的策略源码部署到 TSP 运行时目录, 并触发引擎热重载。
#
# 为什么需要这个脚本
# ------------------
# TSP 刻意把 `data/**` 整个 gitignore 掉 (见 external/tick-stock-panel/.gitignore:
# "data/ 下所有内容均不入库: 这样 git pull 物理上无法影响用户本地 data")。
# 因此 `data/strategies/custom/*.py` **全部不入库** —— 策略的**源头**必须放在
# 量化仓库 (`strategies/`), 这里是唯一被版本控制的地方。
#
# 本脚本把 `strategies/*.py` 同步到 TSP 的运行时目录, 然后调用
# `POST /api/strategies/reload` 让引擎热重载 (引擎会原子替换注册表,
# 任一策略失败时保留上一版)。
#
# 用法:
#   scripts/deploy_strategies.sh              # 同步 + 重载
#   scripts/deploy_strategies.sh --no-reload  # 只同步
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$REPO_DIR/strategies"
DST_DIR="$REPO_DIR/external/tick-stock-panel/data/strategies/custom"
BASE_URL="${TSP_BASE_URL:-http://127.0.0.1:3018}"

RELOAD=1
if [ "${1:-}" = "--no-reload" ]; then
  RELOAD=0
fi

if [ ! -d "$SRC_DIR" ]; then
  echo "❌ 源目录不存在: $SRC_DIR" >&2
  exit 1
fi
if [ ! -d "$DST_DIR" ]; then
  echo "❌ TSP 策略目录不存在: $DST_DIR" >&2
  echo "   (TSP 后端是否已初始化?)" >&2
  exit 1
fi

n=0
for f in "$SRC_DIR"/*.py; do
  [ -e "$f" ] || continue
  base="$(basename "$f")"
  # 不覆盖 TSP 自带的种子策略 —— 只部署本仓库自己的
  cp -f "$f" "$DST_DIR/$base"
  echo "  部署 $base"
  n=$((n + 1))
done

if [ "$n" -eq 0 ]; then
  echo "⚠️ $SRC_DIR 下没有 .py 策略文件"
  exit 0
fi
echo "已同步 $n 个策略 → $DST_DIR"

if [ "$RELOAD" -eq 1 ]; then
  echo "触发引擎热重载 ..."
  resp=$(curl -s --max-time 90 -X POST "$BASE_URL/api/strategies/reload" -w "\n%{http_code}" || true)
  code="${resp##*$'\n'}"
  body="${resp%$'\n'*}"
  if [ "$code" != "200" ]; then
    echo "❌ 重载失败 (HTTP $code): $body" >&2
    exit 1
  fi
  echo "  $body"
  # 重载后校验: 确认每个部署的策略都真的进了注册表
  echo "校验注册表 ..."
  python3 - "$BASE_URL" "$SRC_DIR" <<'PYEOF'
import json, sys, urllib.request
from pathlib import Path

base, src = sys.argv[1], Path(sys.argv[2])
want = {p.stem for p in src.glob("*.py")}
with urllib.request.urlopen(f"{base}/api/strategies", timeout=60) as r:
    data = json.load(r)
have = {s["id"] for s in data["strategies"]}
missing = sorted(want - have)
print(f"  注册表共 {len(have)} 个策略")
if missing:
    print(f"  ❌ 以下策略未注册: {missing}")
    errs = data.get("load_errors") or []
    for e in errs:
        print(f"     {e}")
    sys.exit(1)
print(f"  ✅ 本仓库的 {len(want)} 个策略全部已注册: {sorted(want)}")
PYEOF
fi

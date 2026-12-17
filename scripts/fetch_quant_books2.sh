#!/usr/bin/env bash
# 第二批: 更多量化金融书籍/框架 (网络不稳, 每个仓库重试)
set -u
DEST="${1:?用法: fetch_books2.sh <目标目录>}"
mkdir -p "$DEST"

REPOS=(
  # ── 经典教材的 Python 实现 (AFML / 统计方法) ──
  "PacktPublishing/Hands-On-Quantitative-Financing-with-Python|HandsOnQuantFin"
  "jamesmawm/Portfolio-Optimizer|PortOpt"
  "robertmartin8/PyPortfolioOpt|PyPortfolioOpt"
  "cvxgrp/cvxpy|cvxpy"
  "dppalomino/ModernPortfolioTheory|ModernPortfolioTheory"
  "gbeced/pyPortfolioOpt|pyPortfolioOpt"
  # ── 因子/风险模型 ──
  "stefan-jansen/machine-learning-for-trading-3rd-edition|ML4T-3rd"
  "hudson-and-thames/mlfinpy|mlfinpy"
  "blackarbsinger/quantfinance|quantfinance"
  "ranaroussi/quantstats|quantstats"
  "pmorissette/bt|bt2"
  "cloudQuant/pybroker|pybroker"
  # ── 风险与绩效 ──
  "owkin/Optuna|Optuna"
  "AI4Finance-Foundation/FinGPT|FinGPT"
  # ── 缠论/技术分析 (本仓相关) ──
  "bopo-bopo/chan.py|chanpy"
  "Vespa314/chanlun|chanlun"
  # ── 数据 ──
  "akfamily/akshare|akshare"
  "waditu/tushare|tushare"
  "mementum/backtrader2|backtrader2"
)

for entry in "${REPOS[@]}"; do
  repo="${entry%%|*}"
  name="${entry##*|}"
  if [ -d "$DEST/$name" ]; then
    echo "  [skip] $name 已存在"
    continue
  fi
  ok=0
  for attempt in 1 2 3 4 5; do
    if git clone --depth 1 -q "https://github.com/$repo" "$DEST/$name" 2>/dev/null; then
      ok=1
      break
    fi
    sleep $((attempt * 3))
  done
  if [ $ok -eq 1 ]; then
    echo "  [ok]   $name  ($repo)"
  else
    echo "  [FAIL] $name  ($repo)"
    rm -rf "$DEST/$name"
  fi
done

echo ""
echo "=== 本批完成 ==="
for d in "$DEST"/*/; do
  n=$(find "$d" -type f \( -name '*.md' -o -name '*.rst' -o -name '*.ipynb' -o -name '*.txt' \) -not -path "*/.git/*" 2>/dev/null | wc -l | tr -d ' ')
  echo "  $(basename "$d")  (文档 $n)"
done

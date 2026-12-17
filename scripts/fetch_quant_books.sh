#!/usr/bin/env bash
# 从 GitHub 拉取量化金融经典书籍的开源版本/笔记 (带重试)
# 网络不稳, 每个仓库重试多次
set -u
DEST="${1:?用法: fetch_books.sh <目标目录>}"
mkdir -p "$DEST"

REPOS=(
  "mmschlk/quantfinance|qpythonexample"
  "ranaroussi/yfinance|yfinance"
  "microsoft/qlib|qlib"
  "AI4Finance-Foundation/FinRL|FinRL"
  "kernc/backtesting.py|backtesting-py"
  "pmorissette/bt|bt"
  "stefan-jansen/machine-learning-for-trading|machine-learning-for-trading"
  "hudson-and-thames/mlfinlab|mlfinlab"
  "nautechsystems/nautilus_trader|nautilus_trader"
  "mementum/backtrader|backtrader"
  "robcarver17/pysystemtrade|pysystemtrade"
  "goldmansachs/gs-quant|gs-quant"
  "finos/perspective|perspective"
  "quantopian/pyfolio|pyfolio"
  "quantopian/zipline|zipline"
  "polakowo/vectorbt|vectorbt"
  "quantlib/quantlib|QuantLib"
  "dpguthrie/financial-ml|financial-ml"
  "PacktPublishing/Hands-On-Financial-Trading-with-Python|HandsOnFinTrading"
  "jpmorganchase/abides-jpmc-public|abides"
  "dchadwick/TimeSeriesML|TimeSeriesML"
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
echo "=== 完成, 已下载 ==="
ls -1 "$DEST" 2>/dev/null | while read -r d; do
  n=$(find "$DEST/$d" -type f \( -name '*.md' -o -name '*.rst' -o -name '*.txt' -o -name '*.ipynb' \) 2>/dev/null | wc -l | tr -d ' ')
  echo "  $d  (文档文件 $n 个)"
done

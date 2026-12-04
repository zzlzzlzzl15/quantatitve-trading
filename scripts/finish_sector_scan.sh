#!/usr/bin/env bash
# 板块形态全量扫描的收尾: 等分片跑完 → 合并 → 导出到 TSP
#
# 用法: bash scripts/finish_sector_scan.sh
#
# 幂等: 分片没跑完会提示并退出, 不会破坏已有数据。
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

SHARD_DIR="reports/pattern_events/scan_shards"
OUT="reports/pattern_events/sector_breakouts_v2.parquet"
PY=".venv/bin/python"

# 1) 等分片跑完 (最多等 4 小时)
echo "=== 等待分片完成 ==="
for i in $(seq 1 240); do
  running=$(pgrep -f backtest_breakouts | wc -l | tr -d ' ')
  done_n=$(ls "$SHARD_DIR"/part_*.parquet 2>/dev/null | wc -l | tr -d ' ')
  if [ "$running" -eq 0 ]; then
    echo "  扫描进程已全部结束, 完成分片 $done_n 个"
    break
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "  [$(date +%H:%M)] 仍在运行 $running 个进程, 已完成 $done_n 个分片"
  fi
  sleep 60
done

if [ "$(pgrep -f backtest_breakouts | wc -l | tr -d ' ')" -ne 0 ]; then
  echo "⚠️ 4 小时后仍有进程在跑, 放弃收尾 (分片数据保留, 可稍后重跑本脚本)"
  exit 1
fi

# 2) 检查分片完整性
n=$(ls "$SHARD_DIR"/part_*.parquet 2>/dev/null | wc -l | tr -d ' ')
if [ "$n" -lt 8 ]; then
  echo "⚠️ 只有 $n/8 个分片, 可能有分片失败。日志: logs/shard_*.log"
  ls -la "$SHARD_DIR"/ 2>/dev/null
  exit 1
fi

# 3) 合并
echo "=== 合并分片 ==="
$PY - <<'PYEOF'
import glob
import polars as pl
fs = sorted(glob.glob('reports/pattern_events/scan_shards/part_*.parquet'))
df = pl.concat([pl.read_parquet(f) for f in fs], how='diagonal_relaxed')
df.write_parquet('reports/pattern_events/sector_breakouts_v2.parquet')
print(f'  {len(fs)} 个分片 → {df.height} 行')
print(f'  板块 {df["symbol"].n_unique()} 个, 形态 {df["pattern"].n_unique()} 种')
print(f'  日期 {df["breakout_date"].min()} ~ {df["breakout_date"].max()}')
PYEOF
[ $? -ne 0 ] && { echo "合并失败"; exit 1; }

# 4) 导出到 TSP
echo "=== 导出到 TSP ext-data ==="
$PY scripts/patterns/export_sector_pattern_history.py || { echo "导出失败"; exit 1; }

echo
echo "=== 完成 ==="
echo "TSP 页面: http://127.0.0.1:3011/sector-pattern-history"
echo "数据表:"
echo "  ext_sector_pattern_stats   形态统计"
echo "  ext_sector_pattern_history 事件明细"

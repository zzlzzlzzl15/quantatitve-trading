#!/usr/bin/env bash
# 安装 / 卸载 ST 风险预警的定时任务 (launchd, macOS)。
#
# 用法:
#   bash 脚本/工具/安装ST预警定时任务.sh install    # 安装
#   bash 脚本/工具/安装ST预警定时任务.sh uninstall  # 卸载
#   bash 脚本/工具/安装ST预警定时任务.sh status     # 查看状态
#   bash 脚本/工具/安装ST预警定时任务.sh test      # 立刻手动跑一次
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LABEL="com.zzl.st-risk-screening"
PLIST_SRC="$PROJECT/脚本/形态与突破/com.zzl.st-risk-screening.plist"
PLIST_DST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG_DIR="$PROJECT/logs"

case "${1:-status}" in
  install)
    mkdir -p "$LOG_DIR" "$HOME/Library/LaunchAgents"
    if [ ! -f "$PLIST_SRC" ]; then
      echo "找不到 plist: $PLIST_SRC" >&2
      exit 1
    fi
    # 用当前路径替换 plist 里的绝对路径 (项目可能被移动过)
    sed "s|/Users/zzl/Desktop/个人文件夹/量化交易|$PROJECT|g" \
      "$PLIST_SRC" > "$PLIST_DST"
    plutil -lint "$PLIST_DST"
    # 先卸载旧的再加载 (避免重复注册)
    launchctl unload "$PLIST_DST" 2>/dev/null || true
    launchctl load "$PLIST_DST"
    echo "已安装: $LABEL"
    launchctl list | grep "$LABEL" || echo "  (未在运行列表中, 属正常 —— 它是定时任务, 非常驻)"
    ;;

  uninstall)
    launchctl unload "$PLIST_DST" 2>/dev/null || true
    rm -f "$PLIST_DST"
    echo "已卸载: $LABEL"
    ;;

  status)
    echo "任务: $LABEL"
    if [ -f "$PLIST_DST" ]; then
      echo "  plist 已安装: $PLIST_DST"
      launchctl list | grep "$LABEL" && echo "  ✅ 已加载" || echo "  ⚠️ 未加载 (运行 install)"
    else
      echo "  未安装 (运行 install)"
    fi
    echo
    echo "最新名单:"
    ls -la "$PROJECT/reports/pattern_events/st_剔除名单.csv" 2>/dev/null || echo "  (还没有)"
    echo
    echo "最近日志:"
    tail -5 "$LOG_DIR/st_risk_screening.launchd.log" 2>/dev/null || echo "  (还没有)"
    ;;

  test)
    echo "手动跑一次 ..."
    cd "$PROJECT"
    "$PROJECT/.venv/bin/python" "$PROJECT/脚本/形态与突破/ST风险名单.py"
    ;;

  *)
    echo "用法: $0 {install|uninstall|status|test}" >&2
    exit 1
    ;;
esac

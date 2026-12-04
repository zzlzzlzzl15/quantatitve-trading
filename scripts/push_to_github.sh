#!/usr/bin/env bash
# 推送到 GitHub —— 自动绕过 github.com 的 DNS 污染。
#
# 背景: 本机 DNS 把 github.com 解析到 57.155.223.240 (不通),
#       而 api.github.com 解析到真实 GitHub IP (可达)。
#       所以推送时把 github.com 强行指到可达的真实 IP 即可。
#
# 做法: 用 git 的 http.curloptResolve 选项覆盖 DNS 解析, 不改系统 DNS。
#       依次尝试候选 IP, 第一个可用的就用它推。
#
# 用法:
#   scripts/push_to_github.sh            # 推 main
#   scripts/push_to_github.sh --tag v1.2.0
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# 真实 GitHub IP 候选 (2026-12 实测)。
#
# ⚠️ 为什么候选列表要长: GitHub 的 IP 段很多, 且**同一个段里不同 IP 的可达性
# 也不一样** —— 实测 2026-12-04: DNS 解析出的 20.247.166.64 TCP 握手超时,
# 而 140.82.112.3 / 20.27.177.113 / 20.200.245.247 等完全正常。
# 也就是说"DNS 污染"不是唯一问题, 单个 IP 不可达也很常见。
# 所以顺序: 系统 DNS → 一批候选, 逐个 HTTPS 探测直到有一个通。
#
# 用 _SEP 分隔的字符串而非数组 —— macOS bash 3.2 没有 mapfile, 且 set -u 下
# 空数组展开会报 unbound variable。
_SEP="|"
for _dns_ip in $(dig +short github.com A 2>/dev/null | grep -E '^[0-9]+\.' | head -3); do
  case "$_SEP" in
    *"|${_dns_ip}|"*) continue ;;
  esac
  _SEP="${_SEP}${_dns_ip}|"
done
for _fixed_ip in \
  140.82.112.3 140.82.113.3 140.82.114.3 140.82.116.3 \
  20.27.177.113 20.27.177.116 \
  20.205.243.166 20.205.243.168 \
  20.200.245.247 20.233.83.145 20.26.156.210 \
  20.247.166.64 20.6.7.17 20.248.137.48; do
  case "$_SEP" in
    *"|${_fixed_ip}|"*) continue ;;
  esac
  _SEP="${_SEP}${_fixed_ip}|"
done
# 去掉首尾的 "|"
CANDIDATE_IPS="${_SEP#|}"
CANDIDATE_IPS="${_SEP%|}"
CANDIDATE_IPS="${CANDIDATE_IPS%|}"
IFS='|' read -r -a _IP_LIST <<< "$CANDIDATE_IPS"

TAG=""
if [ "${1:-}" = "--tag" ]; then
  TAG="${2:-}"
fi

pick_ip() {
  for ip in "${_IP_LIST[@]}"; do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 \
           --resolve "github.com:443:$ip" https://github.com/ 2>/dev/null)
    if [ "$code" = "200" ] || [ "$code" = "301" ] || [ "$code" = "302" ]; then
      echo "$ip"
      return 0
    fi
  done
  return 1
}

IP="$(pick_ip)" || {
  echo "找不到可达的 github.com IP —— 当前网络下无法推送。" >&2
  echo "可尝试: scripts/push_via_api.py (需要 GITHUB_TOKEN, 走 api.github.com)" >&2
  exit 1
}
echo "使用 github.com -> $IP"

if [ -n "$TAG" ]; then
  git tag -a "$TAG" -m "release: $TAG" 2>/dev/null || git tag "$TAG"
  git -c http.curloptResolve="github.com:443:$IP" push origin "$TAG" || exit 1
fi

git -c http.curloptResolve="github.com:443:$IP" push origin main || exit 1
echo "完成"

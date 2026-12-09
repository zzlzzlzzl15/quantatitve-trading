"""通过 GitHub REST API 推送多个提交 (绕过 git 协议)。

背景: 本机对 github.com:443 (git smart HTTP) 不稳定, 但 api.github.com 可达。
      GitHub git database API (blobs → tree → commit → ref) 走 api.github.com,
      因此可以逐个提交地完成推送, 不依赖主站连通性。

做法: 取远端 ref 的 commit 为 base, 把本地未同步的提交按时间顺序逐个上传:
      每个 commit 构造自己的 tree (base_tree = 上一 commit 的 tree), 再链式更新 ref。

前提: 需要有效 access token (环境变量 GITHUB_TOKEN / GH_TOKEN)。

用法:
  GITHUB_TOKEN=xxx .venv/bin/python 脚本/工具/push_via_api.py --ref main
"""
from __future__ import annotations
import sys

import argparse
import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
def token() -> str:
    for k in ("GITHUB_TOKEN", "GH_TOKEN"):
        v = os.getenv(k, "").strip()
        if v:
            return v
    raise SystemExit("未找到 GITHUB_TOKEN / GH_TOKEN 环境变量")


TOKEN = token()


def api(method: str, path: str, payload=None, retries: int = 4):
    url = f"{API}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, data=data, method=method,
            headers={
                "Authorization": f"Bearer {TOKEN}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "push-via-api",
                **({"Content-Type": "application/json"} if data else {}),
            })
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:300]
            last = f"HTTP {e.code}: {body}"
            if e.code in (403, 429):
                time.sleep(3 * (attempt + 1))
                continue
            raise SystemExit(f"{method} {path} 失败: {last}")
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(2 * (attempt + 1))
    raise SystemExit(f"{method} {path} 失败: {last}")


def git(*args: str, binary: bool = False):
    out = subprocess.check_output(["git", *args], cwd=ROOT)
    return out if binary else out.decode()


def upload_blob(repo: str, path: Path) -> str:
    raw = path.read_bytes()
    local = git("hash-object", "-w", "--stdin", binary=True) if False else subprocess.check_output(
        ["git", "hash-object", "-w", "--stdin"], cwd=ROOT, input=raw).decode().strip()
    created = api("POST", f"/repos/{repo}/git/blobs", {
        "content": base64.b64encode(raw).decode(), "encoding": "base64"})
    if created.get("sha") != local:
        raise SystemExit(f"blob sha 不一致: 本地 {local} vs GitHub {created.get('sha')} ({path})")
    return created["sha"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="main")
    ap.add_argument("--repo", default="zzlzzlzzl15/quantatitve-trading")
    ap.add_argument("--limit", type=int, default=0, help="最多推送几个提交")
    args = ap.parse_args()

    ref_info = api("GET", f"/repos/{args.repo}/git/ref/heads/{args.ref}")
    remote_sha = ref_info["object"]["sha"]
    commit_info = api("GET", f"/repos/{args.repo}/git/commits/{remote_sha}")
    base_tree = commit_info["tree"]["sha"]
    print(f"远端 {args.ref}: {remote_sha[:8]} (tree {base_tree[:8]})")

    # 本地未同步的提交: 远端 commit 在本地不存在, 无法用 rev-list;
    # 改用「远端最新 commit 的树 vs 本地 HEAD 树」的差集, 或逐个探测远端是否已有该 sha。
    # 最稳: 取本地最近 N 个提交, 逐个 GET 远端, 找到第一个不存在的作为起点。
    local_commits = git("rev-list", "--reverse", "--max-count=60", "HEAD").split()
    pending: list[str] = []
    for sha in local_commits:
        try:
            api("GET", f"/repos/{args.repo}/git/commits/{sha}", retries=1)
        except SystemExit:
            pending.append(sha)
        if len(pending) >= 20:
            break
    if not pending:
        print("本地与远端已同步, 无需推送")
        return
    print(f"待推送 {len(pending)} 个提交: {[c[:8] for c in pending]}")

    parent = remote_sha
    for sha in pending:
        subject = git("log", "-1", "--pretty=%s", sha).strip()
        # 文件列表: 以本地父提交为基准 (第一个提交用本地 merge-base 的父)
        local_parent = git("rev-parse", f"{sha}^").strip()
        files = git("diff-tree", "-r", "--name-only", "--no-commit-id",
                    local_parent, sha).split()
        entries = []
        for f in files:
            p = ROOT / f
            if not p.is_file():
                continue
            blob = upload_blob(args.repo, p)
            mode = "100755" if p.stat().st_mode & 0o111 else "100644"
            entries.append({"path": f, "mode": mode, "type": "blob", "sha": blob})
        tree = api("POST", f"/repos/{args.repo}/git/trees", {
            "base_tree": base_tree, "tree": entries})
        commit = api("POST", f"/repos/{args.repo}/git/commits", {
            "message": subject, "tree": tree["sha"], "parents": [parent]})
        print(f"  {sha[:8]} {subject[:48]} -> tree {tree['sha'][:8]} commit {commit['sha'][:8]}")
        base_tree = tree["sha"]
        parent = commit["sha"]

    # 更新 ref 到最终 commit (fast-forward: 父提交链连续)
    api("PATCH", f"/repos/{args.repo}/git/refs/heads/{args.ref}",
        {"sha": parent, "force": False})
    print(f"完成: {args.ref} -> {parent[:8]}")


if __name__ == "__main__":
    main()

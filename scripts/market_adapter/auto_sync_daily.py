#!/usr/bin/env python3
"""启动/盘后自动同步 TSP 日K(盘后管道: 日K缺口回填 + enriched + 除权)。

面板自身的日K同步是工作日 15:35 的 cron, 错过不补、启动时也不补。
本脚本供 launchd 调用:
  1. 等后端 (127.0.0.1:3018) 就绪;
  2. 判断本地最新日K是否落后于"应已收盘的最近交易日";
  3. 落后则 POST /api/pipeline/run (面板单飞去重, 已有任务在跑直接复用),
     并轮询 /api/pipeline/jobs/{id} 到结束。

仅标准库。launchd 见 com.zzl.tsp-daily-sync.plist。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta

BASE = "http://127.0.0.1:3018"
MARKET_CLOSE = (15, 30)   # 收盘+盘后管道默认时间; 此时点后"今天"才应入入库


def http(method: str, path: str, timeout: int = 30):
    req = urllib.request.Request(BASE + path, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body) if body else {}


def wait_backend(max_wait_s: int) -> bool:
    deadline = time.time() + max_wait_s
    while time.time() < deadline:
        try:
            http("GET", "/api/data/status", timeout=10)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return False


def latest_daily_date() -> date | None:
    st = http("GET", "/api/data/status")
    s = (st.get("daily") or {}).get("latest_date")
    return datetime.strptime(s, "%Y-%m-%d").date() if s else None


def expected_trading_day(now: datetime) -> date | None:
    """应已收盘入库的最近交易日(粗口径: 跳过周末; 法定节假日面板管道自身会无新数据空跑)。

    - 工作日盘后(>=15:30): 今天
    - 工作日盘前/盘中: 上一个工作日
    - 周末: 上一个周五(盘后口径)
    """
    wd = now.weekday()  # 周一0
    d = now.date()
    if wd >= 5:  # 周六/周日 → 回退到周五
        d -= timedelta(days=wd - 4)
    elif (now.hour, now.minute) < MARKET_CLOSE:
        d -= timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
    return d


def run_pipeline(poll_timeout_s: int) -> int:
    job = http("POST", "/api/pipeline/run", timeout=60)
    jid = job.get("job_id") or job.get("id")
    if not jid:
        print("触发未返回 job_id:", json.dumps(job, ensure_ascii=False)[:300], flush=True)
        return 1
    print(f"盘后管道已触发 job={jid}", flush=True)
    deadline = time.time() + poll_timeout_s
    while time.time() < deadline:
        time.sleep(20)
        try:
            j = http("GET", f"/api/pipeline/jobs/{jid}")
        except Exception as e:  # noqa: BLE001
            print("查询任务状态失败(继续等):", e, flush=True)
            continue
        status = j.get("status")
        stage = j.get("stage") or ""
        pct = j.get("stage_pct", j.get("progress", ""))
        print(f"  {status} {stage} {pct}".rstrip(), flush=True)
        if status in ("succeeded", "failed", "error", "cancelled"):
            if status in ("failed", "error"):
                print("管道失败:", json.dumps(j, ensure_ascii=False)[:500], flush=True)
                return 2
            print("盘后管道完成", flush=True)
            return 0
    print("等待管道完成超时", flush=True)
    return 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=int, default=900, help="等后端就绪的最长秒数")
    ap.add_argument("--force", action="store_true", help="不判断缺口, 强制触发")
    ap.add_argument("--poll-timeout", type=int, default=2400)
    args = ap.parse_args()

    if not wait_backend(args.wait):
        print("后端未就绪, 退出", flush=True)
        return 10

    now = datetime.now()
    latest = latest_daily_date()
    expect = expected_trading_day(now)
    print(f"本地最新日K: {latest}, 期望交易日: {expect}", flush=True)

    if not args.force and latest is not None and expect is not None and latest >= expect:
        print("日K已是最新, 无需同步", flush=True)
        return 0
    # 周末/节假日由面板管道自身判定: 无新交易日数据时空跑, 不产生脏数据
    return run_pipeline(args.poll_timeout)


if __name__ == "__main__":
    sys.exit(main())

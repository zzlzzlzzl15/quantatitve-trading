#!/usr/bin/env python3
"""免费行情 HTTP 适配服务 —— 把新浪/腾讯免费行情包装成 TSP 自定义数据源契约。

为 tick-stock-panel 的「自定义 HTTP 数据源」提供四个盘中数据集:

  GET /realtime              全市场实时快照 (新浪批量行情, 8 批 ≈ 2s)
  GET /depth5?symbols=...    五档盘口 (新浪行情字符串内嵌五档, 批量)
  GET /minute?symbols=...    1 分钟 K (新浪 getKLineData, 最近 ~4 交易日)
  GET /full_minute?symbols=...  当日全量分钟 (全量分钟修复轮, 同 minute 形态)
  GET /health                健康检查

单位口径 (与 TSP/TickFlow 对齐):
  - 价格: 元
  - volume: 手 (1 手 = 100 股); 新浪返回股数, 这里 /100 取整
  - amount: 元
  - change_pct / amplitude / turnover_rate: 小数制 (0.0366 = 3.66%)

新浪为首选源, 单源失败自动切换腾讯 (qt.gtimg.cn)。仅用标准库, 无第三方依赖。

用法:
  python3 scripts/market_adapter/server.py                # 127.0.0.1:3021
  python3 scripts/market_adapter/server.py --port 3022
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

LOG = logging.getLogger("market-adapter")

SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "Referer": "https://finance.sina.com.cn",
}
TENCENT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "Referer": "https://gu.qq.com",
}

# 面板标的池 (instruments/part.parquet); 无法读取时用新浪指数成分兜底
PANEL_ROOT = Path(__file__).resolve().parents[2] / "external" / "tick-stock-panel"
INSTRUMENTS = PANEL_ROOT / "data" / "instruments" / "part.parquet"

BEIJING_TZ = timezone(timedelta(hours=8))


def quote_ts_ms(date_s: str | None, time_s: str | None) -> int | None:
    """新浪 date/time (北京墙钟 'YYYY-MM-DD' 'HH:MM:SS') -> epoch 毫秒。"""
    if not date_s or not time_s or len(time_s) < 6:
        return None
    try:
        dt = datetime.strptime(f"{date_s} {time_s[:8]}", "%Y-%m-%d %H:%M:%S")
        return int(dt.replace(tzinfo=BEIJING_TZ).timestamp() * 1000)
    except ValueError:
        return None

QUOTE_BATCH = 800      # 新浪 list= 单次实测 800 代码正常
DEPTH_BATCH = 600      # 五档每批代码数 (响应更大, 保守些)
MINUTE_BATCH = 20      # 分钟K 并发批量大小
MINUTE_WORKERS = 6
HTTP_TIMEOUT = 20

# 全市场快照 60s TTL (线程内单飞, 多消费者共享)
_SNAPSHOT_TTL = 60.0
_snapshot_lock = threading.Lock()
_snapshot_cache: dict = {"ts": 0.0, "rows": None}


# ----------------------------------------------------------------- 代码转换

def to_sina(symbol: str) -> str | None:
    """600519.SH -> sh600519; 000001.SZ -> sz000001; 430047.BJ -> bj430047。"""
    if "." not in symbol:
        return None
    code, ex = symbol.split(".", 1)
    code = code.zfill(6)
    ex = ex.upper()
    if ex == "SH":
        return "sh" + code
    if ex == "SZ":
        return "sz" + code
    if ex == "BJ":
        return "bj" + code
    return None


def to_tencent(symbol: str) -> str | None:
    s = to_sina(symbol)
    return s  # 腾讯同样用 sh/sz/bj 前缀


def from_sina_code(sc: str) -> str | None:
    """sh600519 -> 600519.SH。"""
    if len(sc) < 8:
        return None
    p, code = sc[:2], sc[2:]
    return {"sh": f"{code}.SH", "sz": f"{code}.SZ", "bj": f"{code}.BJ"}.get(p)


# ----------------------------------------------------------------- HTTP 工具

def http_get(url: str, referer: str = "sina", gbk: bool = False,
             timeout: int = HTTP_TIMEOUT) -> str:
    headers = dict(SINA_HEADERS if referer == "sina" else TENCENT_HEADERS)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("gbk", errors="replace") if gbk else raw.decode("utf-8", errors="replace")


# ----------------------------------------------------------------- 实时快照

def _parse_sina_quote_line(line: str) -> dict | None:
    """解析 var hq_str_sh600519=\"...\"; 为一行标准快照。

    新浪字段 (逗号分隔):
      0 名称 | 1 今开 | 2 昨收 | 3 当前价 | 4 最高 | 5 最低 |
      6 买一价 | 7 卖一价 | 8 成交量(股) | 9 成交额(元) |
      10..19 五档: 买1量,买1价,...,买5量,买5价 |
      20..29 卖1量,卖1价,...,卖5量,卖5价 | 30 日期 | 31 时间
    """
    if "=" not in line or '"' not in line:
        return None
    sc = line.split("=")[0].strip().replace("var hq_str_", "")
    payload = line.split('"', 2)[1]
    if not payload:
        return None
    f = payload.split(",")
    if len(f) < 32:
        return None
    symbol = from_sina_code(sc)
    if not symbol:
        return None

    def num(i: int) -> float | None:
        try:
            v = float(f[i])
            return v if v > 0 else None
        except (ValueError, IndexError):
            return None

    open_, prev_close, last = num(1), num(2), num(3)
    high, low = num(4), num(5)
    vol_shares = num(8)
    amount = num(9)
    if last is None or prev_close is None:
        # 停牌/无成交: 仍然返回, 但不伪造价格
        return None

    change_pct = (last - prev_close) / prev_close if prev_close else None
    amplitude = ((high - low) / prev_close) if (high and low and prev_close) else None
    volume_lots = int(vol_shares / 100) if vol_shares is not None else None
    change_amount = last - prev_close

    row = {
        "symbol": symbol,
        "name": f[0],
        "last_price": last,
        "prev_close": prev_close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume_lots,
        "amount": amount,
        "change_pct": change_pct,
        "change_amount": change_amount,
        "amplitude": amplitude,
        "turnover_rate": None,
        "timestamp": quote_ts_ms(
            f[30] if len(f) > 30 else None,
            f[31] if len(f) > 31 else None,
        ),
    }
    # 五档 (股数 -> 手)
    bids, asks = [], []
    for k in range(5):
        bq, bp = num(10 + k * 2), num(11 + k * 2)
        aq, ap = num(20 + k * 2), num(21 + k * 2)
        if bq is not None and bp:
            bids.append([bp, int(bq / 100)])
        if aq is not None and ap:
            asks.append([ap, int(aq / 100)])
    row["bids"], row["asks"] = bids, asks
    return row


def _sina_batch_quotes(sina_codes: list[str]) -> list[dict]:
    url = "https://hq.sinajs.cn/list=" + ",".join(sina_codes)
    text = http_get(url, referer="sina", gbk=True)
    rows = []
    for line in text.splitlines():
        row = _parse_sina_quote_line(line)
        if row:
            rows.append(row)
    return rows


def _parse_tencent_quote(line: str) -> dict | None:
    """v_sh600519="1~名称~代码~现价~昨收~今开~...(买五档量价交错)...~...~日期时间~
       涨跌~涨跌幅~最高~最低~价格/成交量(手)/成交额~成交量(手)~成交额(万)...";"""
    if "=" not in line or '"' not in line:
        return None
    sc = line.split("=")[0].strip().replace("v_", "")
    payload = line.split('"', 2)[1]
    if not payload:
        return None
    f = payload.split("~")
    if len(f) < 46:
        return None
    symbol = from_sina_code(sc)
    if not symbol:
        return None

    def flt(i):
        try:
            return float(f[i])
        except (ValueError, IndexError):
            return None

    last, prev_close, open_ = flt(3), flt(4), flt(5)
    if not last or not prev_close:
        return None
    high, low = flt(33), flt(34)
    volume_lots = flt(36)          # 腾讯成交量单位: 手
    amount_yuan = flt(37)
    if amount_yuan is not None and amount_yuan < 1e8:
        # f37 单位万元: 39808/39808手/58491(万) 形态 —— 数值 >1e6 时已是元
        amount_yuan *= 1e4
    change_pct_raw = flt(32)
    bids, asks = [], []
    # 腾讯索引 9..28: 买1量,买1价,买2量,买2价,... 卖5量,卖5价
    for k in range(5):
        bq, bp = flt(9 + k * 2), flt(10 + k * 2)
        aq, ap = flt(19 + k * 2), flt(20 + k * 2)
        if bq and bp:
            bids.append([bp, int(bq)])
        if aq and ap:
            asks.append([ap, int(aq)])
    return {
        "symbol": symbol,
        "name": f[1],
        "last_price": last,
        "prev_close": prev_close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": int(volume_lots) if volume_lots is not None else None,
        "amount": amount_yuan,
        "change_pct": (change_pct_raw / 100) if change_pct_raw is not None else None,
        "change_amount": flt(31),
        "amplitude": ((high - low) / prev_close) if (high and low) else None,
        "turnover_rate": None,
        "bids": bids,
        "asks": asks,
        "date": (f[30][:8] if len(f) > 30 and len(f[30]) >= 8 else None),
        "time": (f"{f[30][8:10]}:{f[30][10:12]}:{f[30][12:14]}"
                 if len(f) > 30 and len(f[30]) >= 14 else None),
        "timestamp": (
            quote_ts_ms(f"{f[30][:4]}-{f[30][4:6]}-{f[30][6:8]}",
                        f"{f[30][8:10]}:{f[30][10:12]}:{f[30][12:14]}")
            if len(f) > 30 and len(f[30]) >= 14 else None
        ),
    }


def _tencent_batch_quotes(sina_codes: list[str]) -> list[dict]:
    url = "https://qt.gtimg.cn/q=" + ",".join(sina_codes)
    text = http_get(url, referer="tencent", gbk=True)
    rows = []
    for line in text.splitlines():
        row = _parse_tencent_quote(line)
        if row:
            rows.append(row)
    return rows


def batch_quotes(symbols: list[str]) -> list[dict]:
    """批量快照: 新浪优先, 整批失败则腾讯兜底。"""
    codes = [s for s in (to_sina(x) for x in symbols) if s]
    if not codes:
        return []
    try:
        rows = _sina_batch_quotes(codes)
        if rows:
            return rows
        raise RuntimeError("sina empty")
    except Exception as exc:  # noqa: BLE001
        LOG.warning("sina quotes failed (%s), fallback tencent", exc)
        rows = []
        for i in range(0, len(codes), DEPTH_BATCH):
            rows.extend(_tencent_batch_quotes(codes[i:i + DEPTH_BATCH]))
        return rows


def _load_universe() -> list[str]:
    """读取面板 instruments 维表得到全 A 标的池; polars 不可用时用内置列表。"""
    try:
        import polars as pl  # noqa: PLC0415
        df = pl.read_parquet(INSTRUMENTS)
        return df["symbol"].to_list()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("读取 instruments 维表失败 (%s), 使用内置核心标的", exc)
        # 兜底: 沪深主要指数 + 权重股 (极小样本, 仅用于 polars 缺失时)
        return ["000001.SZ", "600519.SH", "601318.SH", "000858.SZ", "600036.SH"]


def market_snapshot(force: bool = False) -> dict:
    """全市场快照 (60s 缓存 + 单飞)。"""
    now = time.time()
    cached = _snapshot_cache["rows"]
    if not force and cached and now - _snapshot_cache["ts"] < _SNAPSHOT_TTL:
        return {"ts": _snapshot_cache["ts"], "rows": cached, "cached": True}
    with _snapshot_lock:
        now = time.time()
        cached = _snapshot_cache["rows"]
        if not force and cached and now - _snapshot_cache["ts"] < _SNAPSHOT_TTL:
            return {"ts": _snapshot_cache["ts"], "rows": cached, "cached": True}
        universe = _load_universe()
        codes = [s for s in (to_sina(x) for x in universe) if s]
        rows: list[dict] = []
        t0 = time.time()
        batches = [codes[i:i + QUOTE_BATCH] for i in range(0, len(codes), QUOTE_BATCH)]
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for part in pool.map(_sina_batch_quotes, batches):
                    rows.extend(part)
            source = "sina"
            if not rows:
                raise RuntimeError("sina all batches empty")
        except Exception as exc:  # noqa: BLE001
            LOG.warning("sina snapshot failed (%s), fallback tencent", exc)
            rows = []
            tb = [codes[i:i + DEPTH_BATCH] for i in range(0, len(codes), DEPTH_BATCH)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                for part in pool.map(_tencent_batch_quotes, tb):
                    rows.extend(part)
            source = "tencent"
        _snapshot_cache["rows"] = rows
        _snapshot_cache["ts"] = time.time()
        LOG.info("snapshot %d rows via %s in %.1fs (universe=%d)",
                 len(rows), source, time.time() - t0, len(codes))
        return {"ts": _snapshot_cache["ts"], "rows": rows, "cached": False}


# ----------------------------------------------------------------- 五档盘口

def depth5(symbols: list[str]) -> list[dict]:
    rows = batch_quotes(symbols)
    out = []
    for r in rows:
        if r.get("bids") and r.get("asks"):
            out.append({
                "symbol": r["symbol"],
                "bids": r["bids"],
                "asks": r["asks"],
                "last_price": r["last_price"],
            })
    return out


# ----------------------------------------------------------------- 分钟 K

def _sina_minute_one(symbol: str, datalen: int = 1000) -> list[dict]:
    sc = to_sina(symbol)
    if not sc:
        return []
    url = (
        "https://quotes.sina.cn/cn/api/json_v2.php/"
        f"CN_MarketDataService.getKLineData?symbol={sc}&scale=1&ma=no&datalen={datalen}"
    )
    text = http_get(url, referer="sina")
    data = json.loads(text)
    if not isinstance(data, list):
        return []
    rows = []
    for bar in data:
        try:
            rows.append({
                "symbol": symbol,
                "datetime": bar["day"],            # "2026-11-27 14:56:00" 北京墙钟
                "open": float(bar["open"]),
                "high": float(bar["high"]),
                "low": float(bar["low"]),
                "close": float(bar["close"]),
                "volume": int(float(bar["volume"]) / 100),   # 股 -> 手
                "amount": float(bar.get("amount") or 0.0),
            })
        except (KeyError, ValueError, TypeError):
            continue
    return rows


def _tencent_minute_one(symbol: str) -> list[dict]:
    """腾讯兜底: web.ifzq.gtimg.cn 当日分时 (HHMM price 累计量 累计额)。"""
    sc = to_tencent(symbol)
    if not sc:
        return []
    url = f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={sc}"
    text = http_get(url, referer="tencent")
    js = json.loads(text)
    node = (js.get("data") or {}).get(sc) or {}
    raw = ((node.get("data") or {}).get("data")) or []
    today = datetime.now().strftime("%Y-%m-%d")
    prev_vol = prev_amt = 0
    rows = []
    for line in raw:
        parts = line.split()
        if len(parts) < 4:
            continue
        hhmm, price, cum_vol, cum_amt = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        bar_vol = max(cum_vol - prev_vol, 0)
        bar_amt = max(cum_amt - prev_amt, 0)
        prev_vol, prev_amt = cum_vol, cum_amt
        rows.append({
            "symbol": symbol,
            "datetime": f"{today} {hhmm[:2]}:{hhmm[2:]}:00",
            "open": price, "high": price, "low": price, "close": price,
            "volume": int(bar_vol),
            "amount": bar_amt,
        })
    return rows


def minute_bars(symbols: list[str], *, today_only: bool = False) -> list[dict]:
    """批量 1m K。today_only=True (全量分钟修复轮) 只返回当日窗口。"""
    today = datetime.now().strftime("%Y-%m-%d")

    def one(sym: str) -> list[dict]:
        try:
            rows = _sina_minute_one(sym, datalen=300 if today_only else 1000)
            if not rows:
                raise RuntimeError("sina empty")
        except Exception as exc:  # noqa: BLE001
            LOG.debug("sina minute %s failed (%s), tencent fallback", sym, exc)
            try:
                rows = _tencent_minute_one(sym)
            except Exception:  # noqa: BLE001
                return []
        if today_only:
            rows = [r for r in rows if r["datetime"].startswith(today)]
        return rows

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=MINUTE_WORKERS) as pool:
        for part in pool.map(one, symbols):
            rows.extend(part)
    return rows


# ----------------------------------------------------------------- HTTP 层

class Handler(BaseHTTPRequestHandler):
    server_version = "MarketAdapter/1.0"

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        path = parsed.path.rstrip("/")
        try:
            if path == "/health":
                self._send({"ok": True, "time": datetime.now().isoformat()})
                return
            if path == "/realtime":
                snap = market_snapshot()
                self._send({"data": snap["rows"], "ts": snap["ts"],
                            "cached": snap["cached"]})
                return
            if path in ("/depth5", "/depth"):
                symbols = self._symbols(qs)
                self._send({"data": depth5(symbols)})
                return
            if path in ("/minute", "/full_minute"):
                symbols = self._symbols(qs)
                if not symbols:
                    self._send({"data": []})
                    return
                rows = minute_bars(symbols, today_only=(path == "/full_minute"))
                self._send({"data": rows})
                return
            self._send({"error": f"unknown path {path}"}, status=404)
        except Exception as exc:  # noqa: BLE001
            LOG.exception("handler error: %s", exc)
            self._send({"error": str(exc)}, status=502)

    @staticmethod
    def _symbols(qs) -> list[str]:
        raw = qs.get("symbols", [""])[0]
        return [s.strip() for s in raw.split(",") if s.strip()]

    def log_message(self, fmt, *args):  # noqa: A003 - 静默默认访问日志
        LOG.debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="免费行情适配服务 (新浪/腾讯 -> TSP)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3021)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    LOG.info("market adapter on http://%s:%d (universe parquet=%s exists=%s)",
             args.host, args.port, INSTRUMENTS, INSTRUMENTS.is_file())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

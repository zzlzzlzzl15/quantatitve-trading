"""三指数形态历史标签 —— 给大盘状态机提供形态级确认。

为什么需要
----------
`detect_rounding` 只能判定"最后一根 K 线处是否成立", 无法回答历史。
要接入状态机 (如"指数进入圆弧底 → 底部确认提前"), 需要**逐日的历史形态标签**。

本脚本对上证/深证/创业板逐日回溯圆弧底 (以及倒头肩等顶部形态), 输出:
  date | index | pattern | quality

口径与其它形态脚本一致:
  - 只用截至当日的数据 (圆弧底/圆弧顶本身无枢轴点, 天然无确认延迟问题);
  - 边沿触发去重 (形态是状态, 连续多日成立只记首次);
  - 指数数据来自 data/akshare_cn_1d (可由 fetch_index_update.py 更新到最新)。

用法:
  .venv/bin/python -m quantlab.patterns.index_pattern_history
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from 路径配置 import ROOT
sys.path.insert(0, str(ROOT))

from quantlab.patterns.detectors.latent import detect_rounding  # noqa: E402

IDX_DIR = ROOT / "data" / "akshare_cn_1d"
INDEXES = {
    "SH000001": "上证指数",
    "SZ399001": "深证成指",
    "SZ399006": "创业板指",
}
LOOKBACKS = (120, 200)


def scan_index(code: str, label: str) -> list[dict]:
    df = pl.read_csv(IDX_DIR / f"{code}.csv", columns=[
        "date", "open", "high", "low", "close", "volume"])
    df = df.with_columns(pl.col("date").str.to_date()).sort("date")
    c = df["close"].to_list()
    h = df["high"].to_list()
    l = df["low"].to_list()
    v = df["volume"].to_list()
    dates = df["date"].to_list()
    n = len(c)
    max_lb = max(LOOKBACKS) * 2 + 10
    if n < max_lb:
        return []

    rows = []
    # 圆弧底 / 圆弧顶 逐日判定 (状态), 边沿触发
    prev: set[str] = set()
    for end in range(max_lb, n):
        cur = set()
        for lb in LOOKBACKS:
            # detect_rounding 需要 lookback 与前置段 (共 2*lb 根) 才能算"前期跌幅",
            # 因此传入完整前缀, 而不是只传形态段。
            s = max(0, end - 2 * lb - 10)
            seg_c, seg_h, seg_l = c[s:end + 1], h[s:end + 1], l[s:end + 1]
            seg_v = v[s:end + 1]
            for key, name in (("rounding_bottom", "圆弧底"), ("rounding_top", "圆弧顶")):
                # 指数: 关闭量能判据 (指数成交量是成分股汇总, 底部反而放大)
                hit = detect_rounding(seg_c, seg_h, seg_l, seg_v,
                                     key=key, lookback=lb, r2_threshold=0.5,
                                     check_volume=False)
                if hit.found:
                    cur.add(name)
                    if name not in prev:
                        rows.append({
                            "date": dates[end], "index": code, "index_name": label,
                            "pattern": name, "quality": round(float(hit.quality), 4),
                            "lookback": lb,
                        })
        prev = cur
    return rows


def main() -> None:
    all_rows = []
    for code, label in INDEXES.items():
        rows = scan_index(code, label)
        print(f"{label}: {len(rows)} 个形态事件")
        all_rows.extend(rows)
    res = pl.DataFrame(all_rows) if all_rows else pl.DataFrame(
        schema={"date": pl.Date, "index": pl.Utf8, "index_name": pl.Utf8,
                 "pattern": pl.Utf8, "quality": pl.Float64, "lookback": pl.Int64})
    if not res.is_empty():
        print("\n按形态与指数统计:")
        print(res.group_by(["index_name", "pattern"]).agg([
            pl.len().alias("n"),
            pl.col("date").min().alias("首次"),
            pl.col("date").max().alias("末次"),
        ]))
    out = ROOT / "reports" / "pattern_events" / "index_patterns.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(out)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()

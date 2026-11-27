"""Local — 本地落盘数据源 provider。

从 TSP 自身的 data/ 目录读取已落盘的数据, 不依赖任何外部 API Key:

  daily       data/kline_daily/date=YYYY-MM-DD/part.parquet        (原始价, volume 手, amount 元)
              data/kline_index_daily/... (asset_type="index")
  adj_factor  data/adj_factor/all.parquet                          (symbol/trade_date/ex_factor)
  financial   data/financials/<table>/part.parquet                  (symbol/period_end/announce_date/指标)

只声明本地真实存在的数据集。minute/depth5/realtime/full_minute 属于盘中实时数据,
本地无法回补, 一律不声明 —— 声明即造假, 会让能力面板误报可用。

方法签名对齐 custom.GenericHTTPProvider(service 分流点按这套签名调用),
插件被 loader 扫描注册后, 各 service 无需改动即可路由。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)

# 只声明真实提供的数据集; 其余数据集 provider_has_dataset 返回 False → 回退 tickflow
_DATASETS = ("daily", "adj_factor", "financial")

_DAILY_SCHEMA = {
    "symbol": pl.String, "date": pl.Date,
    "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
    "volume": pl.Int64, "amount": pl.Float64,
}
_ADJ_SCHEMA = {
    "symbol": pl.String, "trade_date": pl.Date, "ex_factor": pl.Float64,
    "dividend": pl.Float64, "bonus": pl.Float64, "allot": pl.Float64,
    "allot_price": pl.Float64, "prev_close": pl.Float64,
}

# 财务表 → 目录名 (与 financial_sync.FINANCIAL_TABLES 对齐)
_FINANCIAL_TABLES = ("metrics", "income", "balance_sheet", "cash_flow", "shares")


@dataclass
class _LocalConfig:
    name: str = "local"
    display_name: str = "本地数据"
    datasets: dict = field(default_factory=lambda: dict.fromkeys(_DATASETS))


def _data_dir() -> Path:
    """TSP 数据根目录 (settings.data_dir)。"""
    from app.config import settings

    return Path(settings.data_dir)


def _has_parquet(root: Path) -> bool:
    return root.is_dir() and any(root.rglob("*.parquet"))


def available_datasets() -> dict[str, bool]:
    """探测本地实际可提供的数据集 (逐个数据集判定, 不做全局开关)。"""
    root = _data_dir()
    daily_ok = _has_parquet(root / "kline_daily")
    adj_ok = (root / "adj_factor" / "all.parquet").is_file()
    fin_root = root / "financials"
    fin_ok = fin_root.is_dir() and any(
        (fin_root / t / "part.parquet").is_file() for t in _FINANCIAL_TABLES
    )
    return {"daily": daily_ok, "adj_factor": adj_ok, "financial": fin_ok}


def availability() -> tuple[bool, str]:
    """loader 启动自检: 本地存在可提供的数据集即注册为可切换数据源。不抛异常。"""
    try:
        ok = available_datasets()
    except Exception as exc:  # noqa: BLE001 - 自检失败不阻塞启动
        return False, f"本地数据目录不可读: {exc}"
    usable = [k for k, v in ok.items() if v]
    if not usable:
        return False, "本地 data/ 目录暂无数据 (日K / 除权因子 / 财务)"
    return True, "本地数据: " + ", ".join(usable)


class LocalProvider:
    """本地落盘数据源。日K / 除权因子 / 财务三集。"""

    name = "local"
    builtin = True

    def __init__(self) -> None:
        self.config = _LocalConfig()
        # 实际可用的数据集 → config.datasets 决定 provider_has_dataset 的分流结果
        ok = available_datasets()
        self.config.datasets = {k: {} for k, v in ok.items() if v}

    # ------------------------------------------------------------------ daily

    def get_daily(
        self,
        symbols: list[str],
        start_time: datetime | None,
        end_time: datetime | None,
        asset_type: str = "stock",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame:
        """从本地日K 分区读取 (原始价, volume 手, amount 元)。

        资产类型: stock → kline_daily, index → kline_index_daily。
        """
        if not symbols:
            return pl.DataFrame(schema=_DAILY_SCHEMA)
        root = _data_dir() / ("kline_index_daily" if asset_type == "index" else "kline_daily")
        if not root.is_dir():
            return pl.DataFrame(schema=_DAILY_SCHEMA)

        try:
            df = pl.scan_parquet(str(root / "**" / "*.parquet")).collect()
        except Exception as exc:  # noqa: BLE001 - 读取失败降级为空, 由上层回退
            logger.warning("本地日K读取失败 (%s): %s", root, exc)
            return pl.DataFrame(schema=_DAILY_SCHEMA)

        df = df.filter(pl.col("symbol").is_in(symbols))
        if start_time is not None:
            df = df.filter(pl.col("date") >= pl.lit(start_time.date()).cast(pl.Date))
        if end_time is not None:
            df = df.filter(pl.col("date") <= pl.lit(end_time.date()).cast(pl.Date))

        out = df.select(
            pl.col("symbol").cast(pl.String),
            pl.col("date").cast(pl.Date),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").fill_null(0).cast(pl.Int64),
            pl.col("amount").cast(pl.Float64),
        ).sort(["symbol", "date"])
        if on_chunk_done is not None:
            on_chunk_done(len(out), len(out))
        return out

    def iter_daily(
        self,
        symbols: list[str],
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        asset_type: str = "stock",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> Iterator[pl.DataFrame]:
        df = self.get_daily(symbols, start_time, end_time, asset_type, on_chunk_done)
        if not df.is_empty():
            yield df

    # ------------------------------------------------------------- adj_factor

    def get_adj_factors(
        self,
        symbols: list[str],
        start_time: datetime | None,
        end_time: datetime | None,
        asset_type: str = "stock",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame:
        """从本地 adj_factor/all.parquet 读取除权事件 (单事件比值, 非累积)。"""
        if not symbols or asset_type != "stock":
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        path = _data_dir() / "adj_factor" / "all.parquet"
        if not path.is_file():
            return pl.DataFrame(schema=_ADJ_SCHEMA)

        try:
            df = pl.read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("本地除权因子读取失败: %s", exc)
            return pl.DataFrame(schema=_ADJ_SCHEMA)

        df = df.filter(pl.col("symbol").is_in(symbols))
        if start_time is not None:
            df = df.filter(pl.col("trade_date") >= pl.lit(start_time.date()).cast(pl.Date))
        if end_time is not None:
            df = df.filter(pl.col("trade_date") <= pl.lit(end_time.date()).cast(pl.Date))

        out = df.select(
            pl.col("symbol").cast(pl.String),
            pl.col("trade_date").cast(pl.Date),
            pl.col("ex_factor").cast(pl.Float64),
        ).sort(["symbol", "trade_date"])
        if on_chunk_done is not None:
            on_chunk_done(len(out), len(out))
        return out

    # -------------------------------------------------------------- financial

    def get_financials(
        self,
        table: str,
        symbols: list[str],
        latest_only: bool = True,
    ) -> pl.DataFrame:
        """从本地 financials/<table>/part.parquet 读取财务数据。

        latest_only=True → 每个标的只保留最新报告期 (与 fuyao 语义一致)。
        """
        if table not in _FINANCIAL_TABLES or not symbols:
            return pl.DataFrame()
        path = _data_dir() / "financials" / table / "part.parquet"
        if not path.is_file():
            return pl.DataFrame()
        try:
            df = pl.read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("本地财务数据读取失败 (%s): %s", table, exc)
            return pl.DataFrame()

        df = df.filter(pl.col("symbol").is_in(symbols))
        if latest_only and "period_end" in df.columns:
            df = df.sort("period_end").group_by("symbol", maintain_order=True).last()
        return df

    # ------------------------------------------------------------------- misc

    def test_dataset(self, dataset: str, symbols: list[str] | None = None) -> dict:
        """自检某个数据集在本地是否真的可取到数据。"""
        try:
            if dataset == "adj_factor":
                df = self.get_adj_factors(
                    symbols or ["600519.SH"], None, None, "stock",
                )
                return {"ok": not df.is_empty(), "rows": df.height, "message": ""}
            if dataset == "financial":
                df = self.get_financials("metrics", symbols or ["600519.SH"], latest_only=False)
                return {"ok": not df.is_empty(), "rows": df.height, "message": ""}
            if dataset == "daily":
                df = self.get_daily(symbols or ["600519.SH"], None, None, "stock")
                return {"ok": not df.is_empty(), "rows": df.height, "message": ""}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "rows": 0, "message": str(exc)}
        return {"ok": False, "rows": 0, "message": f"本地数据源不提供数据集 {dataset}"}

    def close(self) -> None:
        """无长连接, 无需释放。"""
        return None

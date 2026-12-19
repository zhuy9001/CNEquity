"""Read TongDaXin local daily-bar files from a ``vipdoc`` directory."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import polars as pl

from cnequity.domain.schemas import data_version_for
from cnequity.domain.symbols import format_symbol, parse_symbol

DAY_RECORD = struct.Struct("<5if2i")


@dataclass(frozen=True)
class DayFileResult:
    dataset: str
    symbol: str
    rows: pl.DataFrame
    records_read: int
    rows_in_window: int
    rows_invalid: int
    rows_outside_window: int
    duplicate_dates: int
    out_of_order_dates: int
    trailing_bytes: int


def normalize_symbol(value: str) -> str:
    """Normalize ``600000.SH`` and ``SH600000`` to CNEquity symbol form."""
    raw = value.strip().upper()
    if "." in raw:
        info = parse_symbol(raw)
        if len(info.code) != 6 or not info.code.isdigit():
            raise ValueError(f"invalid symbol {value!r}; use a six-digit market symbol")
        return format_symbol(info.code, info.exchange)
    if len(raw) == 8 and raw[:2] in {"SH", "SZ", "BJ"} and raw[2:].isdigit():
        return format_symbol(raw[2:], raw[:2])
    raise ValueError(f"invalid symbol {value!r}; use 600000.SH or SH600000")


def day_file_path(root: Path, symbol: str) -> Path:
    info = parse_symbol(symbol)
    return root / info.exchange.lower() / "lday" / f"{info.exchange.lower()}{info.code}.day"


def dataset_for_symbol(symbol: str, index_symbols: set[str]) -> str:
    if symbol in index_symbols:
        return "index_bars"
    info = parse_symbol(symbol)
    prefixes = {
        "SH": ("60", "68"),
        "SZ": ("00", "30"),
        "BJ": ("92", "43", "83", "87"),
    }[info.exchange]
    if not info.code.startswith(prefixes):
        raise ValueError(
            f"{symbol} is not in the supported A-share stock prefixes or index list"
        )
    return "daily_bars"


def parse_day_file(
    path: Path,
    symbol: str,
    dataset: str,
    start: date,
    end: date,
    fetched_at: datetime,
) -> DayFileResult:
    """Parse one local ``.day`` file, retaining valid rows in the date window."""
    raw = path.read_bytes()
    record_count, trailing_bytes = divmod(len(raw), DAY_RECORD.size)
    rows_by_date: dict[date, dict] = {}
    conflicted_dates: set[date] = set()
    rows_invalid = 0
    rows_outside_window = 0
    duplicate_dates = 0
    out_of_order_dates = 0
    previous_date: date | None = None

    for offset in range(0, record_count * DAY_RECORD.size, DAY_RECORD.size):
        ymd, open_raw, high_raw, low_raw, close_raw, amount, volume_raw, _reserved = (
            DAY_RECORD.unpack_from(raw, offset)
        )
        year, month, day = ymd // 10000, (ymd // 100) % 100, ymd % 100
        try:
            trade_date = date(year, month, day)
        except ValueError:
            rows_invalid += 1
            continue

        if previous_date is not None and trade_date <= previous_date:
            out_of_order_dates += 1
        previous_date = trade_date

        if trade_date < start or trade_date > end:
            rows_outside_window += 1
            continue

        prices = (open_raw, high_raw, low_raw, close_raw)
        if (
            min(prices) <= 0
            or high_raw < low_raw
            or not low_raw <= open_raw <= high_raw
            or not low_raw <= close_raw <= high_raw
            or not math.isfinite(amount)
            or amount < 0
            or volume_raw < 0
        ):
            rows_invalid += 1
            continue

        price_scale = 100.0
        # Local vipdoc records differ from the online TDX protocol adapter:
        # the sampled .day volume already reconciles with amount / close as 股.
        volume = volume_raw
        row = {
            "symbol": symbol,
            "trade_date": trade_date,
            "open": open_raw / price_scale,
            "high": high_raw / price_scale,
            "low": low_raw / price_scale,
            "close": close_raw / price_scale,
            "volume": volume,
            "amount": float(amount),
            "source": "tdx_local",
            "data_version": data_version_for(dataset),
            "fetched_at": fetched_at,
        }
        if dataset == "index_bars":
            row["frequency"] = "1d"

        if trade_date in rows_by_date or trade_date in conflicted_dates:
            duplicate_dates += 1
            existing = rows_by_date.get(trade_date)
            if existing is not None and existing != row:
                del rows_by_date[trade_date]
                conflicted_dates.add(trade_date)
                rows_invalid += 2
            continue
        rows_by_date[trade_date] = row

    schema = {
        "symbol": pl.Utf8,
        "trade_date": pl.Date,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Int64,
        "amount": pl.Float64,
        "source": pl.Utf8,
        "data_version": pl.Utf8,
        "fetched_at": pl.Datetime(time_unit="us", time_zone="UTC"),
    }
    if dataset == "index_bars":
        schema["frequency"] = pl.Utf8
    rows = pl.DataFrame(
        [rows_by_date[day] for day in sorted(rows_by_date)], schema=schema
    )
    return DayFileResult(
        dataset=dataset,
        symbol=symbol,
        rows=rows,
        records_read=record_count,
        rows_in_window=rows.height,
        rows_invalid=rows_invalid,
        rows_outside_window=rows_outside_window,
        duplicate_dates=duplicate_dates,
        out_of_order_dates=out_of_order_dates,
        trailing_bytes=trailing_bytes,
    )

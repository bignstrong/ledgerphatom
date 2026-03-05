"""
Binance USDT-M Futures: fetch klines (public API, no keys).
"""
import logging
import time
from decimal import Decimal

from binance.um_futures import UMFutures

from config import KLINES_LIMIT, REQUEST_DELAY_SEC

logger = logging.getLogger(__name__)

# Kline array indices (Binance /fapi/v1/klines)
IDX_OPEN_TIME, IDX_OPEN, IDX_HIGH, IDX_LOW, IDX_CLOSE, IDX_VOLUME = 0, 1, 2, 3, 4, 5
IDX_CLOSE_TIME, IDX_TRADES = 6, 8


def _parse_kline(raw: list, symbol: str, interval: str) -> tuple:
    """Convert one kline to DB row: (symbol, interval, open_time, open, high, low, close, volume, close_time, trades)."""
    return (
        symbol,
        interval,
        int(raw[IDX_OPEN_TIME]),
        Decimal(str(raw[IDX_OPEN])),
        Decimal(str(raw[IDX_HIGH])),
        Decimal(str(raw[IDX_LOW])),
        Decimal(str(raw[IDX_CLOSE])),
        Decimal(str(raw[IDX_VOLUME])),
        int(raw[IDX_CLOSE_TIME]),
        int(raw[IDX_TRADES]),
    )


def fetch_klines(
    symbol: str,
    interval: str,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    limit: int = KLINES_LIMIT,
) -> list[tuple]:
    """
    Fetch klines from Binance USDT-M Futures. Returns list of DB-ready rows.
    """
    client = UMFutures()
    kwargs = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time_ms is not None:
        kwargs["startTime"] = start_time_ms
    if end_time_ms is not None:
        kwargs["endTime"] = end_time_ms

    resp = client.klines(**kwargs)
    if not resp:
        return []
    rows = [_parse_kline(k, symbol, interval) for k in resp]
    time.sleep(REQUEST_DELAY_SEC)
    return rows

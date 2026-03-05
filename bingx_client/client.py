"""
BingX USDT-M Swap: klines via official REST API (public, no keys).
Docs: https://bingx-api.github.io/docs/#/en-us/swapV2/market.html
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import KLINES_LIMIT, REQUEST_DELAY_SEC

logger = logging.getLogger(__name__)

BINGX_BASE_URL = "https://open-api.bingx.com"
KLINES_PATH = "/openApi/swap/v2/quote/klines"

MAX_RETRIES = 4
RETRY_BACKOFF = 2  # seconds: 2, 4, 8, 16

def _get_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=MAX_RETRIES,
        backoff_factor=RETRY_BACKOFF,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    # pool_maxsize for parallel fetch_klines (6 workers × multiple scans)
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=10,
        pool_maxsize=30,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

_session = _get_session()

# Interval in ms for close_time (BingX uses same names as we do)
INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "3d": 259_200_000,
}


def _symbol_to_bingx(symbol: str) -> str:
    """BTCUSDT -> BTC-USDT (BingX format)."""
    if "-" in symbol:
        return symbol
    if symbol.endswith("USDT"):
        return f"{symbol[:-4]}-USDT"
    return symbol


def _symbol_from_bingx(bingx_symbol: str) -> str:
    """BTC-USDT -> BTCUSDT (storage format)."""
    return bingx_symbol.replace("-", "")


def _get(obj: dict, *keys: str, default=0):
    """First existing key in dict (support camelCase/snake_case)."""
    for k in keys:
        if k in obj:
            return obj[k]
    return default


def _parse_kline(raw: dict, symbol_storage: str, interval: str) -> tuple:
    """
    Convert one kline to DB row.
    BingX may return: time or openTime (ms), open, high, low, close, volume.
    closeTime optional; else computed from interval. trades=0 (not in API).
    """
    open_time = int(_get(raw, "time", "openTime", default=0))
    interval_ms = INTERVAL_MS.get(interval, 3_600_000)
    close_time = int(_get(raw, "closeTime", default=open_time + interval_ms - 1))
    return (
        symbol_storage,
        interval,
        open_time,
        Decimal(str(_get(raw, "open", default=0))),
        Decimal(str(_get(raw, "high", default=0))),
        Decimal(str(_get(raw, "low", default=0))),
        Decimal(str(_get(raw, "close", default=0))),
        Decimal(str(_get(raw, "volume", default=0))),
        close_time,
        0,
    )


def fetch_klines(
    symbol: str,
    interval: str,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    limit: int = KLINES_LIMIT,
) -> list[tuple]:
    """
    Fetch klines from BingX USDT-M Swap. Returns list of DB-ready rows.
    symbol: storage format (e.g. BTCUSDT); converted to BTC-USDT for API.
    """
    url = f"{BINGX_BASE_URL}{KLINES_PATH}"
    bingx_symbol = _symbol_to_bingx(symbol)
    params = {
        "symbol": bingx_symbol,
        "interval": interval,
        "limit": min(limit, 1440),  # BingX max 1440 per request
    }
    if start_time_ms is not None:
        params["startTime"] = start_time_ms
    if end_time_ms is not None:
        params["endTime"] = end_time_ms

    try:
        r = _session.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as e:
        logger.warning("BingX request failed: %s — retrying after pause", type(e).__name__)
        time.sleep(5)
        try:
            r = _get_session().get(url, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception:
            logger.error("BingX retry also failed for %s %s", params.get("symbol"), interval)
            return []
    except ValueError as e:
        logger.error("BingX invalid JSON: %s", e)
        return []

    if data.get("code") != 0:
        logger.warning("BingX API error: code=%s msg=%s", data.get("code"), data.get("msg"))
        return []

    raw_list = data.get("data") or []
    if not raw_list:
        return []

    # API may return list of objects or list of arrays
    rows = []
    for item in raw_list:
        if isinstance(item, dict):
            row = _parse_kline(item, symbol, interval)
        else:
            # [time, open, high, low, close, volume, ...]
            row = (
                symbol,
                interval,
                int(item[0]),
                Decimal(str(item[1])),
                Decimal(str(item[2])),
                Decimal(str(item[3])),
                Decimal(str(item[4])),
                Decimal(str(item[5])),
                int(item[0]) + INTERVAL_MS.get(interval, 3_600_000) - 1,
                0,
            )
        rows.append(row)

    time.sleep(REQUEST_DELAY_SEC)
    return rows


def fetch_klines_parallel(
    symbols: list[str],
    intervals: list[str],
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    max_workers: int = 6,
) -> int:
    """
    Fetch klines for all (symbol, interval) pairs in parallel.
    Returns total rows upserted. Upserts to DB internally.
    """
    from db.connection import upsert_ohlcv

    if end_time_ms is None:
        end_time_ms = int(time.time() * 1000)
    if start_time_ms is None:
        start_time_ms = end_time_ms - 24 * 3600 * 1000

    tasks = [(s, i) for s in symbols for i in intervals]
    total = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(
                fetch_klines,
                symbol=s,
                interval=i,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
            ): (s, i)
            for s, i in tasks
        }
        for fut in as_completed(futures):
            rows = fut.result()
            if rows:
                n = upsert_ohlcv(rows)
                total += n
    logger.info("Candles updated (parallel): %d rows from %d requests", total, len(tasks))
    return total

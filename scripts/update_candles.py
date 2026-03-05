"""
Auto-update: fetch latest closed candle for each (symbol, interval) and upsert.
Designed to run every 1–5 min (e.g. cron or systemd timer).
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import INTERVALS, SYMBOLS
from db.connection import init_schema, upsert_ohlcv
from bingx_client.client import fetch_klines

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    init_schema()  # создаёт таблицу ohlcv, если её ещё нет
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - 24 * 3600 * 1000  # last 24h so we get latest closed candles
    total = 0
    for symbol in SYMBOLS:
        for interval in INTERVALS:
            rows = fetch_klines(
                symbol=symbol,
                interval=interval,
                start_time_ms=start_ms,
                end_time_ms=end_ms,
            )
            if rows:
                n = upsert_ohlcv(rows)
                total += n
    logger.info("Update done. Rows upserted: %s", total)


if __name__ == "__main__":
    main()

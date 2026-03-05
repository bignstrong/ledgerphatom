"""
Backfill OHLCV: fetch max available history for all configured symbols.
Paginates backward from now. Per-TF backfill depth from config.
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    BACKFILL_DAYS_MAP,
    BACKFILL_DAYS,
    INTERVALS,
    KLINES_LIMIT,
    SECONDS_PER_DAY,
    SYMBOLS,
)
from db.connection import init_schema, upsert_ohlcv
from bingx_client.client import fetch_klines, INTERVAL_MS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    init_schema()
    now_ms = int(time.time() * 1000)

    total = 0
    for symbol in SYMBOLS:
        for interval in INTERVALS:
            days = BACKFILL_DAYS_MAP.get(interval, BACKFILL_DAYS)
            target_start = now_ms - days * SECONDS_PER_DAY * 1000

            logger.info("Backfilling %s %s (%d days)", symbol, interval, days)
            chunk_end = now_ms
            sym_rows = 0

            while chunk_end > target_start:
                rows = fetch_klines(
                    symbol=symbol,
                    interval=interval,
                    end_time_ms=chunk_end,
                    limit=KLINES_LIMIT,
                )
                if not rows:
                    break

                n = upsert_ohlcv(rows)
                sym_rows += n
                total += n

                earliest = min(r[2] for r in rows)
                if earliest >= chunk_end:
                    break
                chunk_end = earliest - 1

            logger.info("  -> %s %s done (%d rows)", symbol, interval, sym_rows)

    logger.info("Backfill complete. Total rows upserted: %s", total)


if __name__ == "__main__":
    main()

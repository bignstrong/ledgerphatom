"""
PostgreSQL connection and schema init. Sync for MVP.
"""
import logging
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.rows import dict_row

from config import DATABASE_URL

logger = logging.getLogger(__name__)


def get_conn():
    """Return a connection (caller must close or use as context manager)."""
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def _strip_sql_comments(block: str) -> str:
    """Убирает строки-комментарии (-- ...) из начала и конца блока."""
    lines = [line for line in block.split("\n") if line.strip() and not line.strip().startswith("--")]
    return "\n".join(lines).strip()


def init_schema():
    """Create ohlcv table and indexes from schema.sql."""
    schema_path = Path(__file__).parent / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    statements = [
        _strip_sql_comments(s)
        for s in sql.split(";")
        if _strip_sql_comments(s)
    ]
    with get_conn() as conn:
        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt.rstrip(";") + ";")
        conn.commit()
    logger.info("Schema initialized.")


def upsert_ohlcv(rows: list[tuple]):
    """
    Insert klines; on conflict (symbol, interval, open_time) do update.
    Each row: (symbol, interval, open_time, open, high, low, close, volume, close_time, trades).
    """
    if not rows:
        return 0
    stmt = """
    INSERT INTO ohlcv (symbol, "interval", open_time, open, high, low, close, volume, close_time, trades)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (symbol, "interval", open_time) DO UPDATE SET
        open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
        close = EXCLUDED.close, volume = EXCLUDED.volume,
        close_time = EXCLUDED.close_time, trades = EXCLUDED.trades
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.executemany(stmt, rows)
        conn.commit()
        return len(rows)


OHLCV_COLUMNS = ["symbol", "interval", "open_time", "open", "high", "low", "close", "volume"]


def load_ohlcv_df(symbol: str | None = None, interval: str | None = None) -> pd.DataFrame:
    """Load OHLCV from DB into DataFrame. Optional filter by symbol and/or interval."""
    conditions, params = [], []
    if symbol is not None:
        conditions.append("symbol = %s")
        params.append(symbol)
    if interval is not None:
        conditions.append('"interval" = %s')
        params.append(interval)
    where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
    sql = f'''SELECT symbol, "interval", open_time, "open", high, low, "close", volume
              FROM ohlcv{where} ORDER BY symbol, "interval", open_time'''
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    df = pd.DataFrame(rows, columns=OHLCV_COLUMNS)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"], how="all")
    return df.reset_index(drop=True)


def load_ohlcv_bulk(
    symbols: list[str],
    intervals: list[str],
) -> dict[tuple[str, str], pd.DataFrame]:
    """
    Load OHLCV for all (symbol, interval) pairs in one query.
    Returns dict[(symbol, interval)] -> DataFrame.
    """
    if not symbols or not intervals:
        return {}
    placeholders = []
    params = []
    for s in symbols:
        for i in intervals:
            placeholders.append("(%s, %s)")
            params.extend([s, i])
    placeholders_str = ", ".join(placeholders)
    sql = f'''SELECT symbol, "interval", open_time, "open", high, low, "close", volume
              FROM ohlcv WHERE (symbol, "interval") IN (VALUES {placeholders_str})
              ORDER BY symbol, "interval", open_time'''
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    if not rows:
        return {}
    df_all = pd.DataFrame(rows, columns=OHLCV_COLUMNS)
    for col in ("open", "high", "low", "close", "volume"):
        df_all[col] = pd.to_numeric(df_all[col], errors="coerce")
    df_all = df_all.dropna(subset=["open", "high", "low", "close"], how="all")
    result = {}
    for s in symbols:
        for i in intervals:
            subset = df_all[(df_all["symbol"] == s) & (df_all["interval"] == i)]
            if not subset.empty:
                result[(s, i)] = subset.reset_index(drop=True)
    return result

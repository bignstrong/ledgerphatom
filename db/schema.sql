-- Phase 1: OHLCV storage. One row per (symbol, interval, open_time).
-- No lookahead: we only store closed candles.

CREATE TABLE IF NOT EXISTS ohlcv (
    symbol     VARCHAR(20) NOT NULL,
    "interval" VARCHAR(10) NOT NULL,
    open_time  BIGINT      NOT NULL,
    open       NUMERIC(20, 8) NOT NULL,
    high       NUMERIC(20, 8) NOT NULL,
    low        NUMERIC(20, 8) NOT NULL,
    close      NUMERIC(20, 8) NOT NULL,
    volume     NUMERIC(30, 8) NOT NULL,
    close_time BIGINT      NOT NULL,
    trades     INTEGER     NOT NULL,
    PRIMARY KEY (symbol, "interval", open_time)
);

CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_interval_time
    ON ohlcv (symbol, "interval", open_time);

CREATE INDEX IF NOT EXISTS idx_ohlcv_open_time
    ON ohlcv (open_time);

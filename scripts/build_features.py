"""
Feature Engineering: OHLCV -> indicators -> MTF -> per-TF parquets.

Produces: data/features_{tf}.parquet  for each signal TF (1m, 5m, 15m).
"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import INTERVALS, MTF_INTERVALS, SIGNAL_INTERVALS, SYMBOLS
from db.connection import get_conn, load_ohlcv_df
from features.indicators import add_indicators
from features.mtf import build_mtf_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"


def _first_indicator_col(signal_tf: str) -> str:
    """Pick a non-null indicator column for dropna warmup based on TF."""
    return "macd_line"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading OHLCV from DB...")
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM ohlcv")
            n = cur.fetchone()["count"]
    logger.info("Table ohlcv: %s rows", n)
    if n == 0:
        logger.warning("No data in ohlcv. Run backfill first.")
        return

    df_all = load_ohlcv_df()
    if df_all.empty:
        logger.warning("Loaded 0 rows after filter.")
        return

    for signal_tf in SIGNAL_INTERVALS:
        logger.info("=== Building features for signal TF: %s ===", signal_tf)
        frames = []

        for symbol in SYMBOLS:
            df_sig = df_all[
                (df_all["symbol"] == symbol) & (df_all["interval"] == signal_tf)
            ].copy()
            if df_sig.empty:
                logger.debug("Skip %s %s: no data", symbol, signal_tf)
                continue

            df_sig = add_indicators(df_sig)

            higher_dfs = {}
            for htf in MTF_INTERVALS:
                df_h = df_all[
                    (df_all["symbol"] == symbol) & (df_all["interval"] == htf)
                ].copy()
                if not df_h.empty:
                    df_h = add_indicators(df_h)
                    higher_dfs[htf] = df_h

            also_higher_signal_tfs = [
                tf for tf in SIGNAL_INTERVALS
                if tf != signal_tf
            ]
            for htf in also_higher_signal_tfs:
                if htf not in higher_dfs:
                    df_h = df_all[
                        (df_all["symbol"] == symbol) & (df_all["interval"] == htf)
                    ].copy()
                    if not df_h.empty:
                        df_h = add_indicators(df_h)
                        higher_dfs[htf] = df_h

            mtf = build_mtf_dataset(df_sig, higher_dfs, signal_tf=signal_tf)
            warmup_col = _first_indicator_col(signal_tf)
            if warmup_col in mtf.columns:
                mtf = mtf.dropna(subset=[warmup_col])
            frames.append(mtf)
            logger.info("  %s %s: %d rows", symbol, signal_tf, len(mtf))

        if not frames:
            logger.warning("No data for TF %s", signal_tf)
            continue

        out = pd.concat(frames, ignore_index=True)
        out_path = OUTPUT_DIR / f"features_{signal_tf}.parquet"
        out.to_parquet(out_path, index=False)
        logger.info("Saved %d rows -> %s", len(out), out_path)

    logger.info("Feature build complete.")


if __name__ == "__main__":
    main()

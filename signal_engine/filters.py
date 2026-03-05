"""
Market filters: skip signals in unfavorable conditions.
"""
import logging

import pandas as pd

from config import ML_STRICT

logger = logging.getLogger(__name__)

ATR_FLAT_PERCENTILE = 35 if ML_STRICT else 25  # ML_STRICT: ещё меньше сигналов на «спящем» рынке
MIN_RSI_LONG, MAX_RSI_LONG = (35, 65) if ML_STRICT else (30, 72)
MIN_RSI_SHORT, MAX_RSI_SHORT = (35, 75) if ML_STRICT else (28, 78)


def is_flat_market(row: pd.Series, atr_pct_threshold: float) -> bool:
    atr_pct = row.get("atr_pct", 0)
    return atr_pct < atr_pct_threshold


def is_rsi_extreme(row: pd.Series, direction: str = "long") -> bool:
    rsi = row.get("rsi", 50)
    if direction.lower() == "short":
        return rsi < MIN_RSI_SHORT or rsi > MAX_RSI_SHORT
    return rsi < MIN_RSI_LONG or rsi > MAX_RSI_LONG


def _get_htf_trend(row: pd.Series) -> float:
    """Check higher-TF EMA alignment. Supports both old and new column naming."""
    for col in ("h4h_ema9_above_21", "h4_ema9_above_21", "h1h_ema9_above_21"):
        if col in row.index:
            v = row.get(col)
            if pd.notna(v):
                return float(v)
    return 1.0


def is_htf_bearish(row: pd.Series) -> bool:
    return _get_htf_trend(row) < 0.5


def compute_atr_threshold(df: pd.DataFrame, percentile: int = ATR_FLAT_PERCENTILE) -> float:
    if "atr_pct" not in df.columns or df.empty:
        return 0.0
    return df["atr_pct"].quantile(percentile / 100.0)


def apply_filters(
    row: pd.Series,
    atr_pct_threshold: float,
    direction: str = "long",
) -> tuple[bool, str]:
    """
    LONG: skip if flat, RSI extreme, or HTF bearish.
    SHORT: skip if flat, RSI extreme, or HTF bullish.
    """
    if is_flat_market(row, atr_pct_threshold):
        return False, "FLAT_MARKET"

    if is_rsi_extreme(row, direction):
        return False, "RSI_EXTREME"

    htf_bullish = _get_htf_trend(row) >= 0.5
    if direction.lower() == "long" and not htf_bullish:
        return False, "HTF_BEARISH"
    if direction.lower() == "short" and htf_bullish:
        return False, "HTF_BULLISH"

    return True, "OK"

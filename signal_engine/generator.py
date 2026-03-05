"""
Signal generator: combines ML predictions + filters + risk management.
Produces ready-to-send trade signals.
"""
import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from config import ML_ATR_SL_MULT, ML_ATR_TP_MULT, ML_PROB_THRESHOLD
from signal_engine.filters import apply_filters, compute_atr_threshold
from signal_engine.risk import RiskState, check_risk

logger = logging.getLogger(__name__)


@dataclass
class Signal:
    symbol: str
    interval: str
    direction: str
    entry_price: float
    sl_price: float
    tp_price: float
    ml_proba: float
    position_size_usd: float
    risk_reward: float
    rsi: float
    macd_hist: float
    ema9_above_21: bool
    h4_rsi: float
    atr_pct: float
    timestamp: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "interval": self.interval,
            "direction": self.direction,
            "entry": self.entry_price,
            "sl": self.sl_price,
            "tp": self.tp_price,
            "ml_proba": self.ml_proba,
            "position_size_usd": self.position_size_usd,
            "risk_reward": self.risk_reward,
            "rsi": self.rsi,
            "macd_hist": self.macd_hist,
            "ema9_above_21": self.ema9_above_21,
            "h4_rsi": self.h4_rsi,
            "atr_pct": self.atr_pct,
            "timestamp": self.timestamp,
        }


def generate_signals(
    df: pd.DataFrame,
    risk_state: RiskState,
    interval: str = "1h",
    direction: str = "long",
    threshold: float = ML_PROB_THRESHOLD,
    sl_mult: float = ML_ATR_SL_MULT,
    tp_mult: float = ML_ATR_TP_MULT,
) -> list[Signal]:
    """
    Scan latest rows for actionable signals.
    direction: "long" | "short". Uses ml_proba_long / ml_proba_short column.
    """
    proba_col = f"ml_proba_{direction.lower()}"
    if proba_col not in df.columns:
        proba_col = "ml_proba" if direction.lower() == "long" else proba_col
    if proba_col not in df.columns:
        logger.warning("No %s column — run predict first", proba_col)
        return []

    atr_threshold = compute_atr_threshold(df)
    signals = []
    dir_upper = direction.upper()

    for idx in range(len(df)):
        row = df.iloc[idx]
        proba = row.get(proba_col)
        if pd.isna(proba) or proba < threshold:
            continue

        passed, filter_reason = apply_filters(row, atr_threshold, direction)
        if not passed:
            logger.debug(
                "Signal filtered %s %s: %s (proba=%.3f)",
                row.get("symbol", "?"), dir_upper, filter_reason, proba,
            )
            continue

        close = row["close"]
        atr = row.get("atr", 0)
        if pd.isna(atr) or atr <= 0:
            continue

        entry = close
        if direction.lower() == "short":
            sl = entry + sl_mult * atr
            tp = entry - tp_mult * atr
            rr = (entry - tp) / max(sl - entry, 1e-9)
        else:
            sl = entry - sl_mult * atr
            tp = entry + tp_mult * atr
            rr = (tp - entry) / max(entry - sl, 1e-9)

        allowed, risk_reason, pos_size = check_risk(risk_state, entry, sl)
        if not allowed:
            logger.debug("Signal blocked by risk: %s (%s)", row.get("symbol", "?"), risk_reason)
            continue

        h4_rsi_val = 0.0
        for col in ("h4h_rsi", "h4_rsi"):
            if col in row.index:
                v = row.get(col, 0)
                if pd.notna(v):
                    h4_rsi_val = float(v)
                    break

        sig = Signal(
            symbol=row.get("symbol", "UNKNOWN"),
            interval=interval,
            direction=dir_upper,
            entry_price=round(entry, 4),
            sl_price=round(sl, 4),
            tp_price=round(tp, 4),
            ml_proba=round(proba, 4),
            position_size_usd=round(pos_size, 2),
            risk_reward=round(rr, 2),
            rsi=round(row.get("rsi", 0), 2),
            macd_hist=round(row.get("macd_hist", 0), 4),
            ema9_above_21=bool(row.get("ema9_above_21", 0)),
            h4_rsi=round(h4_rsi_val, 2),
            atr_pct=round(row.get("atr_pct", 0), 4),
            timestamp=int(row.get("open_time", 0)),
        )
        signals.append(sig)
        logger.debug(
            "SIGNAL: %s %s %s @ %.4f prob=%.2f RR=%.1f",
            sig.symbol, sig.interval, dir_upper, sig.entry_price, sig.ml_proba, sig.risk_reward,
        )

    return signals

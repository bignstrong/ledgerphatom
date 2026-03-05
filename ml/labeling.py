"""
Target labeling for ML: ATR-based TP/SL with configurable RR.

LONG: TP above entry, SL below. Label=1 if price hits TP first.
SHORT: TP below entry, SL above. Label=1 if price hits TP first.

NO lookahead in features — labels use only future price action.
"""
import numpy as np
import pandas as pd

from config import ML_ATR_SL_MULT, ML_ATR_TP_MULT, ML_TARGET_HORIZON


def add_target(
    df: pd.DataFrame,
    horizon: int = ML_TARGET_HORIZON,
    sl_mult: float = ML_ATR_SL_MULT,
    tp_mult: float = ML_ATR_TP_MULT,
    direction: str = "long",
) -> pd.DataFrame:
    """
    Add binary target column based on ATR TP/SL logic.

    direction: "long" | "short"
    - long: TP=entry+tp_mult*atr, SL=entry-sl_mult*atr. Label=1 if TP hit first.
    - short: TP=entry-tp_mult*atr, SL=entry+sl_mult*atr. Label=1 if TP hit first.

    Adds: target (0/1), tp_price, sl_price.
    """
    out = df.copy()
    close = out["close"].values
    atr = out["atr"].values
    n = len(out)
    is_short = direction.lower() == "short"

    target = np.full(n, np.nan)
    tp_prices = np.full(n, np.nan)
    sl_prices = np.full(n, np.nan)

    for i in range(n - horizon):
        entry = close[i]
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        if is_short:
            sl = entry + sl_mult * a
            tp = entry - tp_mult * a
        else:
            sl = entry - sl_mult * a
            tp = entry + tp_mult * a
        tp_prices[i] = tp
        sl_prices[i] = sl

        hit = 0
        for j in range(i + 1, min(i + horizon + 1, n)):
            low_j = out["low"].iat[j]
            high_j = out["high"].iat[j]
            if is_short:
                if high_j >= sl:
                    hit = 0
                    break
                if low_j <= tp:
                    hit = 1
                    break
            else:
                if low_j <= sl:
                    hit = 0
                    break
                if high_j >= tp:
                    hit = 1
                    break
        target[i] = hit

    out["target"] = target
    out["tp_price"] = tp_prices
    out["sl_price"] = sl_prices
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return list of feature columns (exclude meta/target/price cols)."""
    exclude = {
        "symbol", "interval", "open_time", "open", "high", "low", "close",
        "volume", "close_time", "trades",
        "target", "tp_price", "sl_price",
    }
    return [c for c in df.columns if c not in exclude]

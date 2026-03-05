"""
MTF (Multi-Timeframe): merge signal-TF data with higher-TF indicators.

For each signal-TF row, attach the last closed candle from every higher TF
using merge_asof(direction='backward') — no lookahead.

Higher-TF columns get a prefix like h1h_, h4h_, h5m_, h15m_.
"""
import pandas as pd


FEATURE_COLS = [
    "ema9", "ema21", "ema9_above_21",
    "rsi", "macd_line", "macd_signal", "macd_hist",
    "atr", "atr_pct", "ema9_slope4",
]

_INTERVAL_ORDER = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}


def _higher_tfs(signal_tf: str, available_tfs: list[str]) -> list[str]:
    """Return TFs strictly higher than signal_tf, sorted ascending."""
    sig_rank = _INTERVAL_ORDER.get(signal_tf, 0)
    higher = [tf for tf in available_tfs if _INTERVAL_ORDER.get(tf, 0) > sig_rank]
    return sorted(higher, key=lambda t: _INTERVAL_ORDER.get(t, 0))


def merge_with_higher_tf(
    df_signal: pd.DataFrame,
    df_higher: pd.DataFrame,
    higher_tf: str,
) -> pd.DataFrame:
    """Attach indicator columns from a higher TF with prefix h{tf}_."""
    if df_signal.empty or df_higher.empty:
        return df_signal

    prefix = f"h{higher_tf}_"
    cols = [c for c in FEATURE_COLS if c in df_higher.columns]
    if not cols:
        return df_signal

    right = df_higher[["symbol", "open_time"] + cols].copy()
    right = right.rename(columns={c: f"{prefix}{c}" for c in cols})
    right = right.sort_values(["symbol", "open_time"])

    left = df_signal.sort_values(["symbol", "open_time"])
    return pd.merge_asof(
        left, right,
        on="open_time",
        by="symbol",
        direction="backward",
    )


def build_mtf_dataset(
    df_signal: pd.DataFrame,
    higher_dfs: dict[str, pd.DataFrame],
    signal_tf: str = "1h",
) -> pd.DataFrame:
    """
    Full MTF dataset: signal-TF indicators + every higher-TF indicator set.

    higher_dfs: {"1h": df_1h_with_indicators, "4h": df_4h_with_indicators, ...}
    """
    result = df_signal.copy()
    for htf in _higher_tfs(signal_tf, list(higher_dfs.keys())):
        df_h = higher_dfs.get(htf)
        if df_h is not None and not df_h.empty:
            result = merge_with_higher_tf(result, df_h, htf)
    return result

"""
Индикаторы без lookahead: только прошлые данные (rolling/ewm).
Параметры: EMA 9/21, RSI 14, MACD 12/26/9, ATR 14.
"""
import pandas as pd


# Параметры индикаторов (можно вынести в config при необходимости)
EMA_FAST, EMA_SLOW = 9, 21
RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
ATR_PERIOD = 14


def _ewm(series: pd.Series, span: int) -> pd.Series:
    """EMA с span (без lookahead)."""
    return series.ewm(span=span, adjust=False).mean()


def add_ema(df: pd.DataFrame) -> pd.DataFrame:
    """EMA 9 и EMA 21 по close."""
    out = df.copy()
    out["ema9"] = _ewm(out["close"], EMA_FAST)
    out["ema21"] = _ewm(out["close"], EMA_SLOW)
    out["ema9_above_21"] = (out["ema9"] > out["ema21"]).astype(float)
    return out


def add_rsi(df: pd.DataFrame) -> pd.DataFrame:
    """RSI 14 по close."""
    out = df.copy()
    delta = out["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(span=RSI_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    out["rsi"] = (100 - (100 / (1 + rs))).fillna(50)
    return out


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """MACD 12/26/9: macd_line, signal_line, histogram."""
    out = df.copy()
    ema12 = _ewm(out["close"], MACD_FAST)
    ema26 = _ewm(out["close"], MACD_SLOW)
    out["macd_line"] = ema12 - ema26
    out["macd_signal"] = _ewm(out["macd_line"], MACD_SIGNAL)
    out["macd_hist"] = out["macd_line"] - out["macd_signal"]
    return out


def add_atr(df: pd.DataFrame) -> pd.DataFrame:
    """ATR 14 (True Range, затем EWM для сглаживания)."""
    out = df.copy()
    high, low, close = out["high"], out["low"], out["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    out["atr"] = tr.ewm(span=ATR_PERIOD, adjust=False).mean()
    out["atr_pct"] = (out["atr"] / close).replace(0, pd.NA).fillna(0)
    return out


def add_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Структура: наклон быстрой EMA за 4 свечи (нормализованный по цене)."""
    out = df.copy()
    if "ema9" not in out.columns:
        out["ema9"] = _ewm(out["close"], EMA_FAST)
    out["ema9_slope4"] = (out["ema9"] - out["ema9"].shift(4)) / out["close"].replace(0, pd.NA)
    out["ema9_slope4"] = out["ema9_slope4"].fillna(0)
    return out


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет все индикаторы к OHLCV DataFrame (без lookahead)."""
    df = add_ema(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_atr(df)
    df = add_structure(df)
    return df

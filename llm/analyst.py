"""
OpenAI LLM integration: generates human-readable analysis for ML signals.

Used AFTER XGBoost makes a prediction — the LLM does NOT make trading
decisions; it only provides supplementary commentary for Telegram messages.
"""
import logging
from typing import Any

from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_MODEL

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a professional crypto trading analyst assistant.
You receive structured data about a potential LONG or SHORT trade signal generated
by an ML model (XGBoost). Your job:
1. Summarize the signal in 3-5 sentences (Russian language).
2. Highlight key supporting/conflicting indicators.
3. Assess the confidence level (high / medium / low).
4. Note any risks.
Do NOT give financial advice. State clearly this is an automated analysis.
Keep it concise — this goes into a Telegram message.
"""


def _get_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY not set. Add it to .env: OPENAI_API_KEY=sk-..."
        )
    return OpenAI(api_key=OPENAI_API_KEY)


def analyze_signal(signal_data: dict[str, Any]) -> str:
    """
    Generate LLM commentary for a trading signal.

    signal_data example:
    {
        "symbol": "BTCUSDT",
        "direction": "LONG",
        "ml_proba": 0.72,
        "entry": 67500.0,
        "sl": 66800.0,
        "tp": 68900.0,
        "rsi": 55.2,
        "macd_hist": 120.5,
        "ema9_above_21": True,
        "h4_rsi": 58.0,
        "atr_pct": 0.018,
        "feature_importances_top5": ["rsi", "macd_hist", ...],
    }
    """
    user_msg = (
        f"ML Signal:\n"
        f"Symbol: {signal_data.get('symbol', '?')}\n"
        f"Direction: {signal_data.get('direction', 'LONG')}\n"
        f"ML Probability: {signal_data.get('ml_proba', 0):.2%}\n"
        f"Entry: {signal_data.get('entry', '?')}\n"
        f"SL: {signal_data.get('sl', '?')}\n"
        f"TP: {signal_data.get('tp', '?')}\n"
        f"RSI (1h): {signal_data.get('rsi', '?')}\n"
        f"MACD Hist: {signal_data.get('macd_hist', '?')}\n"
        f"EMA9 > EMA21: {signal_data.get('ema9_above_21', '?')}\n"
        f"4h RSI: {signal_data.get('h4_rsi', '?')}\n"
        f"ATR%: {signal_data.get('atr_pct', '?')}\n"
    )
    top_feats = signal_data.get("feature_importances_top5")
    if top_feats:
        user_msg += f"Top-5 features by importance: {', '.join(top_feats)}\n"

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=400,
            temperature=0.3,
        )
        text = response.choices[0].message.content.strip()
        logger.info("LLM analysis generated (%d chars)", len(text))
        return text
    except Exception as e:
        logger.error("OpenAI API error: %s", e)
        return "(LLM analysis unavailable)"


# Ограничение: 128k токенов — таблицы/числа дают много токенов, лимит консервативно
MAX_REPORT_CHARS = 30_000


def analyze_training_report(report_text: str) -> str:
    """
    Ask LLM to interpret walk-forward training results.
    Report truncated if too long for model context.
    """
    if len(report_text) > MAX_REPORT_CHARS:
        report_text = (
            report_text[: MAX_REPORT_CHARS - 200]
            + f"\n\n[... truncated, {len(report_text) - MAX_REPORT_CHARS} chars omitted ...]"
        )
        logger.warning("Report truncated to %d chars for LLM context", MAX_REPORT_CHARS)

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a quantitative ML engineer reviewing "
                        "walk-forward backtest results for a crypto trading model. "
                        "Provide analysis in Russian. Be specific and actionable."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Here are the walk-forward validation results:\n\n"
                        f"{report_text}\n\n"
                        f"Analyze: is the model stable? Overfitting signs? "
                        f"What should we tune? Should we proceed to backtesting?"
                    ),
                },
            ],
            max_tokens=600,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error("OpenAI API error: %s", e)
        return "(LLM analysis unavailable)"

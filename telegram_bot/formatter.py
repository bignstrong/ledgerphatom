"""
Format trade signals for Telegram messages.
Uses HTML parse mode for clean formatting.
"""
from datetime import datetime, timezone

from signal_engine.generator import Signal


_TF_EMOJI = {"1m": "⚡", "5m": "🔥", "15m": "📊", "1h": "🕐", "4h": "📅"}


def format_signal(signal: Signal, llm_comment: str = "") -> str:
    """Format a single signal as a Telegram message (HTML)."""
    ts = datetime.fromtimestamp(signal.timestamp / 1000, tz=timezone.utc)
    time_str = ts.strftime("%Y-%m-%d %H:%M UTC")

    prob_bar = _prob_bar(signal.ml_proba)
    rr_str = f"{signal.risk_reward:.1f}:1"
    tf_emoji = _TF_EMOJI.get(signal.interval, "📊")
    tf_label = signal.interval.upper()

    lines = [
        f"<b>{'🟢' if signal.direction == 'LONG' else '🔴'} {signal.symbol} — {signal.direction}</b>",
        f"{tf_emoji} <b>[{tf_label}]</b>",
        "",
        f"📍 Entry:  <code>{signal.entry_price}</code>",
        f"🛑 SL:     <code>{signal.sl_price}</code>",
        f"🎯 TP:     <code>{signal.tp_price}</code>",
        f"⚖️ RR:     <code>{rr_str}</code>",
        "",
        f"🤖 ML:     {prob_bar} {signal.ml_proba:.1%}",
        f"📊 RSI:    <code>{signal.rsi}</code>",
        f"📈 MACD:   <code>{signal.macd_hist}</code>",
        f"📉 4h RSI: <code>{signal.h4_rsi}</code>",
        f"💰 Size:   <code>${signal.position_size_usd:,.0f}</code>",
        "",
        f"🕐 {time_str}",
    ]

    if llm_comment:
        lines.append("")
        lines.append(f"<i>{llm_comment}</i>")

    lines.append("")
    lines.append("<i>⚠️ Автоматический сигнал. Не является финансовой рекомендацией.</i>")

    return "\n".join(lines)


def format_daily_summary(
    signals_count: int,
    wins: int,
    losses: int,
    daily_pnl: float,
    capital: float,
) -> str:
    """Format daily summary message."""
    wr = wins / max(signals_count, 1) * 100

    lines = [
        "<b>📋 Дневной отчёт</b>",
        "",
        f"Сигналов:  <code>{signals_count}</code>",
        f"✅ Побед:   <code>{wins}</code>",
        f"❌ Потерь:  <code>{losses}</code>",
        f"📊 WR:      <code>{wr:.1f}%</code>",
        f"💵 PnL:     <code>{daily_pnl:+.2f}%</code>",
        f"💰 Капитал: <code>${capital:,.2f}</code>",
        "",
        "<i>Paper Trading — реальные деньги не используются</i>",
    ]
    return "\n".join(lines)


def _prob_bar(proba: float, width: int = 10) -> str:
    """Visual probability bar."""
    filled = round(proba * width)
    return "█" * filled + "░" * (width - filled)

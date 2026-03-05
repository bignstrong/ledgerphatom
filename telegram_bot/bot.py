"""
Telegram bot with interactive UI (inline buttons) — aiogram 3.

Commands:
  /start  — welcome + main menu
  /status — current bot state
  /stats  — today's signal stats

Buttons:
  Status / Stats / Signals ON-OFF
"""
import logging
from datetime import datetime, timezone
from typing import Any

from aiogram import Bot, Router, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from config import BOT_SIGNAL_INTERVALS, SYMBOLS, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_IDS

logger = logging.getLogger(__name__)

router = Router()

# ── Shared state (set by run_bot.py) ─────────────────────────────────
bot_state: dict[str, Any] = {
    "start_time": None,
    "last_scan": {},
    "signals_today": 0,
    "signals_total": 0,
    "paused": False,
}

_signals_enabled: dict[int | str, bool] = {}


def is_signals_enabled(chat_id: int | str) -> bool:
    return _signals_enabled.get(int(chat_id), True)


def _main_menu_kb() -> InlineKeyboardMarkup:
    paused = bot_state.get("paused", False)
    return InlineKeyboardMarkup(inline_keyboard=[
        [
            InlineKeyboardButton(text="📡 Status", callback_data="status"),
            InlineKeyboardButton(text="📊 Stats", callback_data="stats"),
        ],
        [
            InlineKeyboardButton(text="🔔 Signals ON/OFF", callback_data="toggle_signals"),
            InlineKeyboardButton(
                text="▶️ Bot ON" if paused else "⏸ Bot OFF",
                callback_data="toggle_bot",
            ),
        ],
    ])


@router.message(F.text == "/start")
async def cmd_start(message: Message) -> None:
    text = (
        "<b>🤖 AI Trading Bot</b>\n\n"
        "Paper-trading mode. Сигналы генерируются автоматически на ТФ: "
        f"<code>{', '.join(BOT_SIGNAL_INTERVALS)}</code>\n\n"
        f"Монеты: <code>{len(SYMBOLS)}</code>\n\n"
        "Выберите действие:"
    )
    await message.answer(text, reply_markup=_main_menu_kb())


@router.message(F.text == "/status")
async def cmd_status(message: Message) -> None:
    await message.answer(_build_status_text(), reply_markup=_main_menu_kb())


@router.message(F.text == "/stats")
async def cmd_stats(message: Message) -> None:
    await message.answer(_build_stats_text(), reply_markup=_main_menu_kb())


async def _safe_edit(callback: CallbackQuery, text: str, reply_markup: InlineKeyboardMarkup) -> None:
    """Edit message, ignore TelegramBadRequest when content unchanged."""
    try:
        await callback.message.edit_text(text, reply_markup=reply_markup)
    except TelegramBadRequest as e:
        if "message is not modified" not in str(e).lower():
            raise


@router.callback_query(F.data == "status")
async def cb_status(callback: CallbackQuery) -> None:
    await callback.answer()
    await _safe_edit(callback, _build_status_text(), _main_menu_kb())


@router.callback_query(F.data == "stats")
async def cb_stats(callback: CallbackQuery) -> None:
    await callback.answer()
    await _safe_edit(callback, _build_stats_text(), _main_menu_kb())


@router.callback_query(F.data == "toggle_bot")
async def cb_toggle_bot(callback: CallbackQuery) -> None:
    await callback.answer()
    bot_state["paused"] = not bot_state.get("paused", False)
    state_str = "⏸ приостановлен" if bot_state["paused"] else "▶️ работает"
    await _safe_edit(callback, f"Бот: <b>{state_str}</b>", _main_menu_kb())


@router.callback_query(F.data == "toggle_signals")
async def cb_toggle_signals(callback: CallbackQuery) -> None:
    await callback.answer()
    chat_id = callback.message.chat.id
    current = _signals_enabled.get(chat_id, True)
    _signals_enabled[chat_id] = not current
    state_str = "🔕 OFF" if current else "🔔 ON"
    await _safe_edit(callback, f"Сигналы: <b>{state_str}</b>", _main_menu_kb())


def _build_status_text() -> str:
    start = bot_state.get("start_time")
    if start:
        uptime = datetime.now(timezone.utc) - start
        hours, rem = divmod(int(uptime.total_seconds()), 3600)
        mins, secs = divmod(rem, 60)
        uptime_str = f"{hours}h {mins}m {secs}s"
    else:
        uptime_str = "not started"

    scan_lines = []
    for tf, ts in bot_state.get("last_scan", {}).items():
        scan_lines.append(f"  {tf}: <code>{ts}</code>")
    scan_text = "\n".join(scan_lines) if scan_lines else "  ещё не было"

    paused = bot_state.get("paused", False)
    bot_line = "\n⏸ <b>Бот приостановлен</b> — сканы не идут.\n" if paused else ""
    return (
        "<b>📡 Bot Status</b>\n\n"
        f"⏱ Uptime: <code>{uptime_str}</code>\n"
        f"📋 Symbols: <code>{len(SYMBOLS)}</code>\n"
        f"📊 Signal TFs: <code>{', '.join(BOT_SIGNAL_INTERVALS)}</code>"
        f"{bot_line}\n\n"
        f"🔄 Last scan:\n{scan_text}"
    )


def _build_stats_text() -> str:
    return (
        "<b>📊 Today's Stats</b>\n\n"
        f"Signals today: <code>{bot_state.get('signals_today', 0)}</code>\n"
        f"Signals total: <code>{bot_state.get('signals_total', 0)}</code>\n\n"
        "<i>Paper Trading — реальные деньги не используются</i>"
    )


def create_bot() -> Bot:
    """Create the aiogram Bot instance."""
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN not set")
    return Bot(
        token=TELEGRAM_BOT_TOKEN,
        default=DefaultBotProperties(
            parse_mode=ParseMode.HTML,
            link_preview_is_disabled=True,
        ),
    )


async def send_message(bot: Bot, chat_id: str | int, text: str) -> bool:
    try:
        await bot.send_message(chat_id=int(chat_id), text=text)
        logger.info("Message sent to %s (%d chars)", chat_id, len(text))
        return True
    except Exception as e:
        logger.error("Failed to send message to %s: %s", chat_id, e)
        return False

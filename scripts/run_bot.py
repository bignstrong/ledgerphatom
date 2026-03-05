"""
Main bot entry point: aiogram Dispatcher + multi-TF signal scanning.

Uses asyncio tasks for periodic scheduling:
  - Every 60s:  scan 1m signals
  - Every 300s: scan 5m signals
  - Every 900s: scan 15m signals

docker-compose up -d  starts this and it runs forever.
"""
import asyncio
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from aiogram import Dispatcher

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    BINGX_DEMO_MODE,
    BOT_SIGNAL_INTERVALS,
    INTERVALS,
    ML_SEND_MIN_PROBA,
    MTF_INTERVALS,
    OPENAI_API_KEY,
    SYMBOLS,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_IDS,
    MODELS_DIR,
)
from db.connection import init_schema, load_ohlcv_bulk, load_ohlcv_df
from bingx_client.client import fetch_klines_parallel
from bingx_client.trade import get_positions, place_signal_order
from features.indicators import add_indicators
from features.mtf import build_mtf_dataset
from ml.predict import predict_proba
from signal_engine.generator import Signal, generate_signals
from signal_engine.risk import RiskState
from telegram_bot.formatter import format_signal
from telegram_bot.bot import (
    bot_state,
    create_bot,
    is_signals_enabled,
    router,
    send_message,
)

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/bot.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

risk_state = RiskState()

# Dedup: не ставить повторный ордер по тому же (symbol, direction, interval, candle_time)
# Ключ = (symbol, direction, interval, open_time), храним последние 200
_recent_order_keys: list[tuple[str, str, str, int]] = []
_MAX_RECENT_KEYS = 200

SCAN_INTERVALS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
}
# Stagger startup so 1m/5m/15m don't all fetch at once (avoids connection pool spike)
SCAN_INITIAL_DELAY = {"1m": 10, "5m": 35, "15m": 60}


def _ensure_models_exist() -> bool:
    """Check if at least one model exists; if not, run the training pipeline."""
    if not MODELS_DIR.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    existing = list(MODELS_DIR.glob("xgb_*_*.joblib"))
    if existing:
        logger.info("Found %d trained models.", len(existing))
        return True

    logger.info("No trained models found. Running initial pipeline...")
    root = Path(__file__).resolve().parent.parent
    for script_name in ["scripts/backfill.py", "scripts/build_features.py", "scripts/train_model.py"]:
        script_path = root / script_name
        logger.info("Running %s ...", script_name)
        result = subprocess.run([sys.executable, str(script_path)], cwd=str(root))
        if result.returncode != 0:
            logger.error("Pipeline step %s failed (exit %d)", script_name, result.returncode)
            return False
    return True


def _intervals_for_signal_tf(signal_tf: str) -> list[str]:
    """Return [signal_tf] + all higher TFs needed for MTF features (matches build_features.py)."""
    order = {"1m": 1, "5m": 2, "15m": 3, "1h": 4, "4h": 5}
    sig_rank = order.get(signal_tf, 0)
    higher = [tf for tf in INTERVALS if order.get(tf, 0) > sig_rank]
    return [signal_tf] + sorted(higher, key=lambda t: order.get(t, 0))


def update_candles(intervals: list[str] | None = None):
    """Fetch latest candles for all symbols and given intervals (parallel)."""
    if intervals is None:
        intervals = INTERVALS
    fetch_klines_parallel(SYMBOLS, intervals, max_workers=6)


def build_features_for_symbol(
    symbol: str,
    signal_tf: str,
    ohlcv_data: dict[tuple[str, str], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Load OHLCV, compute indicators + MTF for one (symbol, signal_tf).
    If ohlcv_data provided (from load_ohlcv_bulk), use it — else load from DB.
    """
    def _get(s: str, i: str) -> pd.DataFrame:
        if ohlcv_data is not None:
            return ohlcv_data.get((s, i), pd.DataFrame())
        return load_ohlcv_df(symbol=s, interval=i)

    df_sig = _get(symbol, signal_tf)
    if df_sig.empty:
        return pd.DataFrame()

    df_sig = add_indicators(df_sig)

    higher_dfs: dict[str, pd.DataFrame] = {}
    order = {"1m": 1, "5m": 2, "15m": 3, "1h": 4, "4h": 5}
    sig_rank = order.get(signal_tf, 0)
    higher_tfs = [tf for tf in INTERVALS if order.get(tf, 0) > sig_rank]
    for htf in higher_tfs:
        df_h = _get(symbol, htf)
        if not df_h.empty:
            df_h = add_indicators(df_h)
            higher_dfs[htf] = df_h

    mtf = build_mtf_dataset(df_sig, higher_dfs, signal_tf=signal_tf)
    if "macd_line" in mtf.columns:
        mtf = mtf.dropna(subset=["macd_line"])
    return mtf


def _process_symbol_sync(
    symbol: str,
    signal_tf: str,
    ohlcv_data: dict[tuple[str, str], pd.DataFrame],
) -> list[tuple[Signal, str]]:
    """
    Blocking: features -> predict -> signals for one symbol.
    Returns [(signal, llm_comment), ...]. Runs in thread pool.
    """
    result: list[tuple[Signal, str]] = []
    try:
        df = build_features_for_symbol(symbol, signal_tf, ohlcv_data)
        if df.empty or len(df) < 50:
            return result

        df = predict_proba(df, symbol, interval=signal_tf, direction="long")
        try:
            df = predict_proba(df, symbol, interval=signal_tf, direction="short")
        except FileNotFoundError:
            pass
        last_rows = df.tail(5)
        all_signals = []
        for direction in ("long", "short"):
            if f"ml_proba_{direction}" not in last_rows.columns:
                continue
            sigs = generate_signals(last_rows, risk_state, interval=signal_tf, direction=direction)
            if sigs:
                all_signals.append(sigs[-1])
        signals = all_signals

        for sig in signals:
            llm_comment = ""
            if OPENAI_API_KEY:
                try:
                    from llm.analyst import analyze_signal
                    llm_comment = analyze_signal(sig.to_dict())
                except Exception as e:
                    logger.error("LLM error for %s: %s", symbol, e)
            result.append((sig, llm_comment))

    except FileNotFoundError:
        logger.debug("No model for %s/%s — skip", symbol, signal_tf)
    except Exception as e:
        logger.error("Error processing %s/%s: %s", symbol, signal_tf, e, exc_info=True)

    return result


def _fetch_and_load_sync(signal_tf: str) -> dict[tuple[str, str], pd.DataFrame]:
    """Blocking: parallel fetch + bulk DB load. Run in thread pool."""
    tf_intervals = _intervals_for_signal_tf(signal_tf)
    update_candles(intervals=tf_intervals)
    return load_ohlcv_bulk(SYMBOLS, tf_intervals)


def _sync_risk_from_bingx():
    """Sync risk_state.open_positions from BingX when demo trading."""
    try:
        positions = get_positions()
        risk_state.open_positions = len(positions)
    except Exception as e:
        logger.debug("BingX positions sync failed: %s", e)


def _has_position(symbol: str, direction: str) -> bool:
    """Check if we already have open position in (symbol, direction). CCXT format: contracts, side."""
    try:
        positions = get_positions(symbol=symbol)
        for p in positions:
            contracts = float(p.get("contracts", 0) or 0)
            pos_side = (p.get("side") or "").lower()
            if contracts > 0 and direction.upper() == "LONG":
                return True
            if contracts < 0 and direction.upper() == "SHORT":
                return True
            if pos_side == "long" and direction.upper() == "LONG":
                return True
            if pos_side == "short" and direction.upper() == "SHORT":
                return True
    except Exception:
        pass
    return False


async def scan_tf(bot, signal_tf: str):
    """Full scan pipeline for one signal timeframe. Async with parallel symbol processing."""
    logger.info("=== Scan %s ===", signal_tf)

    # Sync risk from BingX positions when demo trading
    if BINGX_DEMO_MODE:
        await asyncio.to_thread(_sync_risk_from_bingx)

    # Blocking: parallel HTTP fetch + single bulk DB query
    ohlcv_data = await asyncio.to_thread(_fetch_and_load_sync, signal_tf)

    # Process all symbols in parallel (each in thread pool — no event loop blocking)
    tasks = [
        asyncio.to_thread(_process_symbol_sync, symbol, signal_tf, ohlcv_data)
        for symbol in SYMBOLS
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Send messages (async, stays on event loop)
    for symbol, result in zip(SYMBOLS, results):
        if isinstance(result, Exception):
            logger.error("Symbol %s failed: %s", symbol, result)
            continue
        for sig, llm_comment in result:
            if sig.ml_proba < ML_SEND_MIN_PROBA:
                logger.debug(
                    "Signal [%s] %s %s prob=%.1f%% < %.0f%% — skip",
                    signal_tf, sig.symbol, sig.direction, sig.ml_proba * 100, ML_SEND_MIN_PROBA * 100,
                )
                continue
            msg = format_signal(sig, llm_comment)
            logger.info(
                "Signal [%s] %s %s @ %.4f prob=%.1f%% → %d chats",
                signal_tf, sig.symbol, sig.direction, sig.entry_price, sig.ml_proba * 100,
                sum(1 for cid in TELEGRAM_CHAT_IDS if is_signals_enabled(cid)),
            )
            bot_state["signals_today"] += 1
            bot_state["signals_total"] += 1

            # Demo trading: place order on BingX VST if enabled
            if BINGX_DEMO_MODE:
                order_key = (sig.symbol, sig.direction, sig.interval, sig.timestamp)
                if order_key in _recent_order_keys:
                    logger.debug("Skip duplicate order %s %s [%s] t=%s", sig.symbol, sig.direction, sig.interval, sig.timestamp)
                elif _has_position(sig.symbol, sig.direction):
                    logger.debug("Skip order: already in %s %s", sig.symbol, sig.direction)
                else:
                    try:
                        resp = place_signal_order(
                            symbol=sig.symbol,
                            direction=sig.direction,
                            entry_price=sig.entry_price,
                            sl_price=sig.sl_price,
                            tp_price=sig.tp_price,
                            position_size_usd=sig.position_size_usd,
                        )
                        if resp.get("code") == 0:
                            _recent_order_keys.append(order_key)
                            if len(_recent_order_keys) > _MAX_RECENT_KEYS:
                                _recent_order_keys.pop(0)
                            msg += "\n\n✅ <b>Ордер выставлен на BingX (VST)</b>"
                        elif resp.get("code") != -1:
                            logger.warning("BingX demo order failed: %s", resp.get("msg", resp))
                    except Exception as e:
                        logger.error("BingX demo order error: %s", e, exc_info=True)

            for chat_id in TELEGRAM_CHAT_IDS:
                if is_signals_enabled(chat_id):
                    await send_message(bot, chat_id, msg)

    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    bot_state["last_scan"][signal_tf] = now_str
    logger.info("=== Scan %s complete ===", signal_tf)


async def _scheduler(bot, signal_tf: str, interval_sec: int):
    """Run scan_tf in a loop with a fixed delay between runs."""
    initial = SCAN_INITIAL_DELAY.get(signal_tf, 10)
    await asyncio.sleep(initial)
    while True:
        if not bot_state.get("paused", False):
            try:
                await scan_tf(bot, signal_tf)
            except Exception as e:
                logger.error("Scheduler error [%s]: %s", signal_tf, e, exc_info=True)
        await asyncio.sleep(interval_sec)


async def on_startup(bot):
    """Send startup message to all configured chats."""
    bot_state["start_time"] = datetime.now(timezone.utc)

    demo_status = "✅ ON (VST)" if BINGX_DEMO_MODE else "❌ OFF"
    startup_msg = (
        "<b>🤖 Bot started</b>\n\n"
        f"Signal TFs: <code>{', '.join(BOT_SIGNAL_INTERVALS)}</code>\n"
        f"Symbols: <code>{len(SYMBOLS)}</code>\n"
        f"Chats: <code>{len(TELEGRAM_CHAT_IDS)}</code>\n"
        f"Demo Trading: <code>{demo_status}</code>\n\n"
        "Send /start for menu."
    )
    for chat_id in TELEGRAM_CHAT_IDS:
        await send_message(bot, chat_id, startup_msg)


async def main_async():
    bot = create_bot()
    dp = Dispatcher()
    dp.include_router(router)

    await on_startup(bot)

    scheduler_tasks = []
    for tf in BOT_SIGNAL_INTERVALS:
        interval_sec = SCAN_INTERVALS.get(tf, 60)
        task = asyncio.create_task(_scheduler(bot, tf, interval_sec))
        scheduler_tasks.append(task)
        initial = SCAN_INITIAL_DELAY.get(tf, 10)
        logger.info("Scheduled scan_%s every %ds (first in %ds)", tf, interval_sec, initial)

    try:
        await dp.start_polling(bot, drop_pending_updates=True)
    finally:
        for task in scheduler_tasks:
            task.cancel()
        await asyncio.gather(*scheduler_tasks, return_exceptions=True)
        await bot.session.close()


def main():
    if not TELEGRAM_BOT_TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN not set. Cannot start bot.")
        sys.exit(1)

    init_schema()
    _ensure_models_exist()

    logger.info("Starting Telegram Bot (aiogram)...")
    logger.info("Symbols: %s", SYMBOLS)
    logger.info("Signal TFs: %s", BOT_SIGNAL_INTERVALS)
    logger.info("Telegram chats: %s", TELEGRAM_CHAT_IDS or "(not set)")

    asyncio.run(main_async())


if __name__ == "__main__":
    main()

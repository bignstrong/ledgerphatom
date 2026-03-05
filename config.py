"""
Config: BingX USDT-M Swap + ML + OpenAI.
Secrets loaded from .env (never commit .env to git).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# ── DB ────────────────────────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/trading_bot")

# ── Telegram ──────────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

_raw_chat_ids = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_CHAT_IDS = [cid.strip() for cid in _raw_chat_ids.split(",") if cid.strip()]

# ── OpenAI ────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ── BingX USDT-M Swap ────────────────────────────────────────────────
_DEFAULT_SYMBOLS = "BTCUSDT,ETHUSDT,BNBUSDT,SOLUSDT,XRPUSDT,ADAUSDT,DOGEUSDT,AVAXUSDT,LINKUSDT,POLUSDT"
SYMBOLS = [s.strip().upper() for s in os.getenv("SYMBOLS", _DEFAULT_SYMBOLS).split(",") if s.strip()]

# Demo trading: при BINGX_DEMO_MODE=1 бот ставит ордера через open-api-vst.bingx.com (VST, без реальных денег)
BINGX_API_KEY = os.getenv("BINGX_API_KEY", "").strip()
BINGX_SECRET_KEY = os.getenv("BINGX_SECRET_KEY", "").strip()
BINGX_DEMO_MODE = os.getenv("BINGX_DEMO_MODE", "").lower() in ("1", "true", "yes")
# one_way — positionSide=BOTH (one-way mode), two_way — LONG/SHORT (hedge mode).
# BingX Demo (VST) использует Hedge mode — требуется two_way, иначе 109400.
_pos_mode = os.getenv("BINGX_POSITION_MODE", "").strip().lower()
BINGX_POSITION_MODE = _pos_mode if _pos_mode in ("one_way", "two_way") else ("two_way" if BINGX_DEMO_MODE else "one_way")
# Лимит размера позиции в USD для демо (VST баланс ограничен). 50–100 USD обычно хватает.
BINGX_DEMO_MAX_POSITION_USD = float(os.getenv("BINGX_DEMO_MAX_POSITION_USD", "50"))

SIGNAL_INTERVALS = ["1m", "5m", "15m"]
MTF_INTERVALS = ["1h", "4h"]
INTERVALS = SIGNAL_INTERVALS + MTF_INTERVALS

# DISABLE_SCALPING=1 — отключить 1m: бот не шлёт 1m сигналы, но 1m остаётся в обучении/фичах
DISABLE_SCALPING = os.getenv("DISABLE_SCALPING", "").lower() in ("1", "true", "yes")
BOT_SIGNAL_INTERVALS = [tf for tf in SIGNAL_INTERVALS if tf != "1m" or not DISABLE_SCALPING]

KLINES_LIMIT = 1440
REQUEST_DELAY_SEC = 0.5

# ── Per-TF backfill depth (days) ─────────────────────────────────────
SECONDS_PER_DAY = 86400
BACKFILL_DAYS_MAP = {
    "1m": 30,
    "5m": 90,
    "15m": 180,
    "1h": 365 * 2,
    "4h": 365 * 2,
}
BACKFILL_DAYS = 365 * 2
BACKFILL_START_MS_OFFSET = BACKFILL_DAYS * SECONDS_PER_DAY * 1000

# ── ML (per-TF settings) ─────────────────────────────────────────────
ML_ATR_SL_MULT = 1.5
ML_ATR_TP_MULT = 3.0
ML_STRICT = os.getenv("ML_STRICT", "").lower() in ("1", "true", "yes")
ML_PROB_THRESHOLD = float(os.getenv("ML_PROB_THRESHOLD", "0.68" if ML_STRICT else "0.60"))
ML_SEND_MIN_PROBA = float(os.getenv("ML_SEND_MIN_PROBA", "0.75"))  # шлём только при proba >= 75%
ML_MIN_ROWS = 600

ML_TF_PARAMS = {
    "1m": {"horizon": 60, "train_bars": 2000, "test_bars": 500},
    "5m": {"horizon": 36, "train_bars": 1000, "test_bars": 250},
    "15m": {"horizon": 12, "train_bars": 400, "test_bars": 100},
}

ML_TARGET_HORIZON = 12
ML_WALKFORWARD_TRAIN_BARS = 400
ML_WALKFORWARD_TEST_BARS = 100

MODELS_DIR = Path(__file__).resolve().parent / "models"

"""
BingX USDT-M Swap: place orders via CCXT (reliable auth).

Supports Demo Trading (VST): sandboxMode = open-api-vst.bingx.com
"""
import logging
import time
from typing import Any

import ccxt

from config import (
    BINGX_API_KEY,
    BINGX_DEMO_MODE,
    BINGX_DEMO_MAX_POSITION_USD,
    BINGX_POSITION_MODE,
    BINGX_SECRET_KEY,
)

logger = logging.getLogger(__name__)

_ccxt_client: ccxt.bingx | None = None


def _to_ccxt_symbol(symbol: str) -> str:
    """BTCUSDT -> BTC/USDT:USDT (CCXT swap format)."""
    if "/" in symbol and ":" in symbol:
        return symbol
    if symbol.endswith("USDT"):
        base = symbol[:-4]
        return f"{base}/USDT:USDT"
    return symbol


def _get_client() -> ccxt.bingx | None:
    """Lazy-init CCXT BingX client."""
    global _ccxt_client
    if not BINGX_API_KEY or not BINGX_SECRET_KEY:
        return None
    if _ccxt_client is None:
        _ccxt_client = ccxt.bingx({
            "apiKey": BINGX_API_KEY,
            "secret": BINGX_SECRET_KEY,
            "sandboxMode": BINGX_DEMO_MODE,
            "options": {"defaultType": "swap"},
        })
        try:
            _ccxt_client.load_markets()
        except Exception as e:
            logger.warning("BingX load_markets failed: %s", e)
    return _ccxt_client


def get_positions(symbol: str | None = None) -> list[dict[str, Any]]:
    """Fetch open positions. Returns list of positions with contracts != 0."""
    client = _get_client()
    if not client:
        return []
    try:
        symbols = [_to_ccxt_symbol(symbol)] if symbol else None
        positions = client.fetch_positions(symbols=symbols)
        return [p for p in positions if float(p.get("contracts", 0) or 0) != 0]
    except Exception as e:
        logger.debug("BingX positions fetch failed: %s", e)
        return []


def _try_set_stop_loss(
    client: ccxt.bingx,
    ccxt_symbol: str,
    direction: str,
    quantity: float,
    sl_price: float,
    position_side: str,
) -> None:
    """Пытается выставить SL на уже открытую позицию. Ошибки логируем, не падаем."""
    sl_side = "sell" if direction.upper() == "LONG" else "buy"
    params: dict[str, Any] = {
        "positionSide": position_side,
        "triggerPrice": sl_price,
        "reduceOnly": True,
    }
    try:
        client.create_order(
            symbol=ccxt_symbol,
            type="STOP_MARKET",
            side=sl_side,
            amount=quantity,
            price=None,
            params=params,
        )
        logger.info("BingX SL set @ %.4f", sl_price)
    except Exception as e:
        logger.debug("BingX SL failed (position may have closed): %s", e)


def get_contract_info(symbol: str) -> tuple[float, int]:
    """Return (min_quantity, quantity_precision) for symbol. Cached via CCXT."""
    client = _get_client()
    if client and client.markets:
        ccxt_sym = _to_ccxt_symbol(symbol)
        m = client.markets.get(ccxt_sym) or client.markets.get(symbol)
        if m:
            min_qty = float(m.get("limits", {}).get("amount", {}).get("min", 0.001) or 0.001)
            prec = int(m.get("precision", {}).get("amount", 5) or 5)
            return (min_qty, prec)
    defaults: dict[str, tuple[float, int]] = {
        "BTCUSDT": (0.001, 5),
        "ETHUSDT": (0.01, 4),
        "BNBUSDT": (0.01, 3),
        "XRPUSDT": (1, 1),
        "ADAUSDT": (1, 0),
        "AVAXUSDT": (0.1, 2),
        "LINKUSDT": (0.1, 2),
        "SOLUSDT": (0.01, 3),
        "ZROUSDT": (0.1, 2),
        "HYPEUSDT": (0.1, 2),
        "ASTERUSDT": (1, 0),
        "POWERUSDT": (1, 0),
        "ZECUSDT": (0.01, 3),
    }
    return defaults.get(symbol, (0.001, 5))


def place_signal_order(
    symbol: str,
    direction: str,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    position_size_usd: float,
) -> dict[str, Any]:
    """
    Place order from Signal via CCXT.

    - quantity = position_size_usd / entry_price
    - Market order first, then SL added separately (BingX 109420)
    """
    if entry_price <= 0:
        return {"code": -1, "msg": "Invalid entry_price"}

    client = _get_client()
    if not client:
        return {"code": -1, "msg": "BINGX_API_KEY and BINGX_SECRET_KEY required"}

    # В демо режиме лимитируем размер — VST баланс ограничен (Insufficient margin)
    size_usd = min(position_size_usd, BINGX_DEMO_MAX_POSITION_USD) if BINGX_DEMO_MODE else position_size_usd

    min_qty, qty_precision = get_contract_info(symbol)
    quantity = size_usd / entry_price
    quantity = round(quantity, qty_precision)
    if quantity <= 0:
        return {"code": -1, "msg": "Quantity rounds to zero"}
    if quantity < min_qty:
        return {"code": -1, "msg": f"Quantity {quantity} below min {min_qty} for {symbol}"}

    side = "buy" if direction.upper() == "LONG" else "sell"
    ccxt_symbol = _to_ccxt_symbol(symbol)

    # one_way → BOTH (иначе 109400), two_way (hedge) → LONG/SHORT
    position_side = "BOTH" if BINGX_POSITION_MODE == "one_way" else direction.upper()

    # BingX 109420 "position not exist": нельзя передавать stopLossPrice при создании — позиции ещё нет.
    # Сначала открываем позицию, затем добавляем SL отдельным вызовом.
    params: dict[str, Any] = {"positionSide": position_side}

    try:
        order = client.create_order(
            symbol=ccxt_symbol,
            type="market",
            side=side,
            amount=quantity,
            params=params,
        )
        logger.info(
            "BingX order filled: %s %s qty=%.6f id=%s",
            side,
            symbol,
            quantity,
            order.get("id", "?"),
        )
        # Добавляем SL отдельно: позиция должна успеть появиться
        time.sleep(1.5)
        _try_set_stop_loss(client, ccxt_symbol, direction, quantity, sl_price, position_side)
        return {"code": 0, "data": {"order": order}}
    except ccxt.InsufficientFunds as e:
        return {"code": 80014, "msg": str(e)}
    except ccxt.AuthenticationError as e:
        logger.warning("BingX auth error: %s", e)
        return {"code": 100001, "msg": str(e)}
    except Exception as e:
        logger.warning("BingX order failed: %s", e)
        err_msg = str(e)
        if "100001" in err_msg or "signature" in err_msg.lower():
            return {"code": 100001, "msg": err_msg}
        return {"code": -1, "msg": err_msg}

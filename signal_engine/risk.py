"""
Risk management module.

Rules:
  - Max risk per trade: 1% of capital
  - Max concurrent open trades: configurable
  - Max daily drawdown: stop trading if daily DD exceeds limit
  - Position sizing based on SL distance
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

MAX_RISK_PER_TRADE = 0.01      # 1%
MAX_CONCURRENT_TRADES = 3
MAX_DAILY_DD_PCT = 3.0         # stop trading if daily DD > 3%


@dataclass
class RiskState:
    """Tracks current risk exposure."""
    capital: float = 10000.0
    daily_start_capital: float = 10000.0
    open_positions: int = 0
    daily_pnl: float = 0.0
    last_reset_date: str = ""
    total_exposure_usd: float = 0.0

    def reset_daily(self):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.last_reset_date != today:
            self.daily_start_capital = self.capital
            self.daily_pnl = 0.0
            self.last_reset_date = today

    @property
    def daily_dd_pct(self) -> float:
        if self.daily_start_capital <= 0:
            return 0.0
        return max(0, (self.daily_start_capital - self.capital) / self.daily_start_capital * 100)

    @property
    def can_trade(self) -> bool:
        if self.open_positions >= MAX_CONCURRENT_TRADES:
            return False
        if self.daily_dd_pct >= MAX_DAILY_DD_PCT:
            return False
        return True


def calculate_position_size(
    capital: float,
    entry_price: float,
    sl_price: float,
    risk_pct: float = MAX_RISK_PER_TRADE,
) -> float:
    """
    Calculate position size in USDT based on SL distance and risk %.

    Returns notional value of the position.
    """
    if entry_price <= 0 or sl_price <= 0:
        return 0.0

    sl_distance_pct = abs(entry_price - sl_price) / entry_price
    if sl_distance_pct < 0.0001:
        return 0.0

    risk_amount = capital * risk_pct
    position_size = risk_amount / sl_distance_pct
    max_position = capital * 5  # max 5x leverage
    return min(position_size, max_position)


def check_risk(
    state: RiskState,
    entry_price: float,
    sl_price: float,
) -> tuple[bool, str, float]:
    """
    Check if a new trade passes risk rules.

    Returns: (allowed, reason, position_size_usd)
    """
    state.reset_daily()

    if not state.can_trade:
        if state.open_positions >= MAX_CONCURRENT_TRADES:
            return False, f"MAX_POSITIONS ({MAX_CONCURRENT_TRADES})", 0.0
        if state.daily_dd_pct >= MAX_DAILY_DD_PCT:
            return False, f"DAILY_DD ({state.daily_dd_pct:.1f}% >= {MAX_DAILY_DD_PCT}%)", 0.0
        return False, "RISK_LIMIT", 0.0

    position_size = calculate_position_size(state.capital, entry_price, sl_price)
    if position_size <= 0:
        return False, "INVALID_SL", 0.0

    return True, "OK", position_size

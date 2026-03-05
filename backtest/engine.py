"""
Realistic backtest engine for USDT-M futures.

Accounts for:
  - Taker commission (0.04% per side on Binance Futures)
  - Slippage (configurable, default 0.02%)
  - Funding rate (avg 0.01% every 8h ≈ 0.03%/day)
  - One position at a time per symbol (no pyramiding)
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import ML_ATR_SL_MULT, ML_ATR_TP_MULT, ML_PROB_THRESHOLD

logger = logging.getLogger(__name__)

COMMISSION_PCT = 0.0004       # 0.04% per side (taker)
SLIPPAGE_PCT = 0.0002         # 0.02% adverse fill
FUNDING_RATE_8H = 0.0001      # 0.01% every 8 hours
BARS_PER_FUNDING = 8          # on 1h timeframe, funding every 8 bars


@dataclass
class Trade:
    entry_bar: int
    entry_time: int
    symbol: str
    direction: str             # "LONG"
    entry_price: float
    sl_price: float
    tp_price: float
    ml_proba: float
    exit_bar: int = -1
    exit_time: int = 0
    exit_price: float = 0.0
    exit_reason: str = ""      # "TP", "SL", "TIMEOUT"
    pnl_pct: float = 0.0
    commission_pct: float = 0.0
    slippage_pct: float = 0.0
    funding_pct: float = 0.0
    net_pnl_pct: float = 0.0
    bars_held: int = 0


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    initial_capital: float = 10000.0

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def win_trades(self) -> int:
        return sum(1 for t in self.trades if t.net_pnl_pct > 0)

    @property
    def loss_trades(self) -> int:
        return sum(1 for t in self.trades if t.net_pnl_pct <= 0)

    @property
    def win_rate(self) -> float:
        return self.win_trades / max(self.total_trades, 1)

    @property
    def gross_profit(self) -> float:
        return sum(t.net_pnl_pct for t in self.trades if t.net_pnl_pct > 0)

    @property
    def gross_loss(self) -> float:
        return abs(sum(t.net_pnl_pct for t in self.trades if t.net_pnl_pct <= 0))

    @property
    def profit_factor(self) -> float:
        return self.gross_profit / max(self.gross_loss, 1e-9)

    @property
    def total_return_pct(self) -> float:
        if not self.equity_curve:
            return 0.0
        return (self.equity_curve[-1] / self.initial_capital - 1) * 100

    @property
    def max_drawdown_pct(self) -> float:
        if not self.equity_curve:
            return 0.0
        peak = self.equity_curve[0]
        max_dd = 0.0
        for eq in self.equity_curve:
            peak = max(peak, eq)
            dd = (peak - eq) / peak
            max_dd = max(max_dd, dd)
        return max_dd * 100

    @property
    def sharpe_ratio(self) -> float:
        if len(self.trades) < 2:
            return 0.0
        returns = [t.net_pnl_pct for t in self.trades]
        mean_r = np.mean(returns)
        std_r = np.std(returns, ddof=1)
        if std_r == 0:
            return 0.0
        trades_per_year = min(len(self.trades), 365 * 2)
        annualization = np.sqrt(trades_per_year)
        return (mean_r / std_r) * annualization

    @property
    def avg_bars_held(self) -> float:
        if not self.trades:
            return 0.0
        return np.mean([t.bars_held for t in self.trades])


def run_backtest(
    df: pd.DataFrame,
    threshold: float = ML_PROB_THRESHOLD,
    sl_mult: float = ML_ATR_SL_MULT,
    tp_mult: float = ML_ATR_TP_MULT,
    horizon: int = 12,
    initial_capital: float = 10000.0,
    risk_per_trade: float = 0.01,
) -> BacktestResult:
    """
    Run realistic backtest on DataFrame with ml_proba column.

    Position sizing: risk_per_trade (1%) of capital on SL distance.
    """
    required = {"close", "high", "low", "atr", "ml_proba", "open_time"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.sort_values("open_time").reset_index(drop=True)
    n = len(df)

    result = BacktestResult(initial_capital=initial_capital)
    capital = initial_capital
    equity = [capital]
    in_trade = False
    current_trade: Trade | None = None

    for i in range(n - 1):
        if in_trade and current_trade is not None:
            high_i = df["high"].iat[i]
            low_i = df["low"].iat[i]
            bars_in = i - current_trade.entry_bar

            exit_price = 0.0
            exit_reason = ""

            if low_i <= current_trade.sl_price:
                exit_price = current_trade.sl_price * (1 - SLIPPAGE_PCT)
                exit_reason = "SL"
            elif high_i >= current_trade.tp_price:
                exit_price = current_trade.tp_price * (1 - SLIPPAGE_PCT)
                exit_reason = "TP"
            elif bars_in >= horizon:
                exit_price = df["close"].iat[i] * (1 - SLIPPAGE_PCT)
                exit_reason = "TIMEOUT"

            if exit_reason:
                raw_pnl = (exit_price - current_trade.entry_price) / current_trade.entry_price
                comm = COMMISSION_PCT * 2
                slip = SLIPPAGE_PCT * 2
                funding_periods = bars_in // BARS_PER_FUNDING
                funding = funding_periods * FUNDING_RATE_8H
                net_pnl = raw_pnl - comm - slip - funding

                sl_dist = abs(current_trade.entry_price - current_trade.sl_price) / current_trade.entry_price
                position_size = (capital * risk_per_trade) / max(sl_dist, 1e-9)
                dollar_pnl = position_size * net_pnl
                capital += dollar_pnl

                current_trade.exit_bar = i
                current_trade.exit_time = int(df["open_time"].iat[i])
                current_trade.exit_price = exit_price
                current_trade.exit_reason = exit_reason
                current_trade.pnl_pct = raw_pnl * 100
                current_trade.commission_pct = comm * 100
                current_trade.slippage_pct = slip * 100
                current_trade.funding_pct = funding * 100
                current_trade.net_pnl_pct = net_pnl * 100
                current_trade.bars_held = bars_in

                result.trades.append(current_trade)
                in_trade = False
                current_trade = None

        if not in_trade:
            proba = df["ml_proba"].iat[i]
            if pd.notna(proba) and proba >= threshold:
                close_i = df["close"].iat[i]
                atr_i = df["atr"].iat[i]
                if pd.notna(atr_i) and atr_i > 0:
                    entry_price = close_i * (1 + SLIPPAGE_PCT)
                    sl = entry_price - sl_mult * atr_i
                    tp = entry_price + tp_mult * atr_i

                    current_trade = Trade(
                        entry_bar=i,
                        entry_time=int(df["open_time"].iat[i]),
                        symbol=df["symbol"].iat[i] if "symbol" in df.columns else "UNKNOWN",
                        direction="LONG",
                        entry_price=entry_price,
                        sl_price=sl,
                        tp_price=tp,
                        ml_proba=proba,
                    )
                    in_trade = True

        equity.append(capital)

    result.equity_curve = equity
    return result

"""
Backtest report generation: text summary + CSV export.
"""
import logging
from io import StringIO
from pathlib import Path

import pandas as pd

from backtest.engine import BacktestResult

logger = logging.getLogger(__name__)


def trades_to_df(result: BacktestResult) -> pd.DataFrame:
    """Convert trades to DataFrame for analysis."""
    if not result.trades:
        return pd.DataFrame()
    rows = []
    for t in result.trades:
        rows.append({
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "symbol": t.symbol,
            "direction": t.direction,
            "entry_price": round(t.entry_price, 4),
            "exit_price": round(t.exit_price, 4),
            "sl_price": round(t.sl_price, 4),
            "tp_price": round(t.tp_price, 4),
            "ml_proba": round(t.ml_proba, 4),
            "exit_reason": t.exit_reason,
            "pnl_pct": round(t.pnl_pct, 4),
            "commission_pct": round(t.commission_pct, 4),
            "slippage_pct": round(t.slippage_pct, 4),
            "funding_pct": round(t.funding_pct, 4),
            "net_pnl_pct": round(t.net_pnl_pct, 4),
            "bars_held": t.bars_held,
        })
    return pd.DataFrame(rows)


def generate_report(result: BacktestResult, symbol: str = "ALL") -> str:
    """Generate text report for backtest results."""
    buf = StringIO()
    buf.write(f"{'='*60}\n")
    buf.write(f"  BACKTEST REPORT — {symbol}\n")
    buf.write(f"{'='*60}\n\n")

    buf.write(f"Initial Capital:   ${result.initial_capital:,.2f}\n")
    if result.equity_curve:
        buf.write(f"Final Capital:     ${result.equity_curve[-1]:,.2f}\n")
    buf.write(f"Total Return:      {result.total_return_pct:+.2f}%\n")
    buf.write(f"Max Drawdown:      {result.max_drawdown_pct:.2f}%\n")
    buf.write(f"Sharpe Ratio:      {result.sharpe_ratio:.2f}\n\n")

    buf.write(f"Total Trades:      {result.total_trades}\n")
    buf.write(f"Wins:              {result.win_trades}\n")
    buf.write(f"Losses:            {result.loss_trades}\n")
    buf.write(f"Win Rate:          {result.win_rate:.2%}\n")
    buf.write(f"Profit Factor:     {result.profit_factor:.2f}\n")
    buf.write(f"Avg Bars Held:     {result.avg_bars_held:.1f}\n\n")

    if result.trades:
        net_pnls = [t.net_pnl_pct for t in result.trades]
        buf.write(f"Avg Trade PnL:     {sum(net_pnls)/len(net_pnls):+.3f}%\n")
        buf.write(f"Best Trade:        {max(net_pnls):+.3f}%\n")
        buf.write(f"Worst Trade:       {min(net_pnls):+.3f}%\n\n")

        exits = {}
        for t in result.trades:
            exits[t.exit_reason] = exits.get(t.exit_reason, 0) + 1
        buf.write("Exit Reasons:\n")
        for reason, count in sorted(exits.items()):
            buf.write(f"  {reason:10s}  {count:4d}  ({count/result.total_trades:.1%})\n")

        total_comm = sum(t.commission_pct for t in result.trades)
        total_slip = sum(t.slippage_pct for t in result.trades)
        total_fund = sum(t.funding_pct for t in result.trades)
        buf.write(f"\nTotal Costs:\n")
        buf.write(f"  Commission:  {total_comm:.3f}%\n")
        buf.write(f"  Slippage:    {total_slip:.3f}%\n")
        buf.write(f"  Funding:     {total_fund:.3f}%\n")

    return buf.getvalue()


def save_report(
    result: BacktestResult,
    symbol: str,
    output_dir: Path,
) -> dict[str, Path]:
    """Save report text + trades CSV + equity CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    report_text = generate_report(result, symbol)
    report_path = output_dir / f"backtest_{symbol}.txt"
    report_path.write_text(report_text, encoding="utf-8")
    paths["report"] = report_path

    trades_df = trades_to_df(result)
    if not trades_df.empty:
        trades_path = output_dir / f"trades_{symbol}.csv"
        trades_df.to_csv(trades_path, index=False)
        paths["trades"] = trades_path

    if result.equity_curve:
        eq_path = output_dir / f"equity_{symbol}.csv"
        eq_df = pd.DataFrame({"bar": range(len(result.equity_curve)), "equity": result.equity_curve})
        eq_df.to_csv(eq_path, index=False)
        paths["equity"] = eq_path

    logger.info("Reports saved for %s: %s", symbol, list(paths.keys()))
    return paths

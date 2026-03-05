"""
Run realistic backtest per (symbol, signal_tf).

Pipeline:
  1. Load features_{tf}.parquet for each signal TF
  2. Add target labels + ML predictions (from saved model)
  3. Run backtest per symbol
  4. Generate reports
"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ML_TF_PARAMS, OPENAI_API_KEY, SIGNAL_INTERVALS, SYMBOLS
from ml.labeling import add_target
from ml.predict import predict_proba
from backtest.engine import run_backtest
from backtest.report import generate_report, save_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPORTS_DIR = DATA_DIR / "backtest_reports"


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_reports = []

    for signal_tf in SIGNAL_INTERVALS:
        feat_path = DATA_DIR / f"features_{signal_tf}.parquet"
        if not feat_path.exists():
            logger.warning("features_%s.parquet not found, skipping", signal_tf)
            continue

        df = pd.read_parquet(feat_path)
        logger.info("=== Backtest TF: %s (%d rows) ===", signal_tf, len(df))

        tf_cfg = ML_TF_PARAMS.get(signal_tf, {})
        horizon = tf_cfg.get("horizon", 12)

        for symbol in SYMBOLS:
            df_sym = df[df["symbol"] == symbol].copy()
            if df_sym.empty:
                continue

            df_sym = df_sym.sort_values("open_time").reset_index(drop=True)

            try:
                df_sym = predict_proba(df_sym, symbol, interval=signal_tf)
            except FileNotFoundError:
                logger.warning("No model for %s/%s — skip", symbol, signal_tf)
                continue

            signal_count = df_sym["ml_signal"].sum()
            if signal_count == 0:
                logger.info("%s/%s: 0 signals, skipping", symbol, signal_tf)
                continue

            logger.info("Backtesting %s/%s (%d signals)", symbol, signal_tf, signal_count)
            result = run_backtest(df_sym, horizon=horizon)

            label = f"{symbol}/{signal_tf}"
            report = generate_report(result, label)
            print(report)
            all_reports.append((label, report, result))

            save_report(result, f"{symbol}_{signal_tf}", REPORTS_DIR)

    if not all_reports:
        logger.warning("No backtest results.")
        return

    combined = "\n\n".join(r for _, r, _ in all_reports)
    combined_path = REPORTS_DIR / "combined_backtest.txt"
    combined_path.write_text(combined, encoding="utf-8")
    logger.info("Combined report: %s", combined_path)

    total_trades = sum(res.total_trades for _, _, res in all_reports)
    total_wins = sum(res.win_trades for _, _, res in all_reports)
    avg_pf = sum(res.profit_factor for _, _, res in all_reports) / len(all_reports)
    max_dd = max(res.max_drawdown_pct for _, _, res in all_reports)

    print(f"\n{'='*60}")
    print(f"  OVERALL SUMMARY")
    print(f"{'='*60}")
    print(f"Symbols/TFs tested: {len(all_reports)}")
    print(f"Total trades:       {total_trades}")
    print(f"Overall win rate:   {total_wins / max(total_trades, 1):.2%}")
    print(f"Avg Profit Factor:  {avg_pf:.2f}")
    print(f"Worst Max DD:       {max_dd:.2f}%")

    if OPENAI_API_KEY:
        try:
            from llm.analyst import analyze_training_report
            llm_out = analyze_training_report(combined)
            llm_path = REPORTS_DIR / "llm_backtest_analysis.txt"
            llm_path.write_text(llm_out, encoding="utf-8")
            print(f"\n=== LLM Analysis ===\n{llm_out}")
        except Exception as e:
            logger.error("LLM analysis failed: %s", e)


if __name__ == "__main__":
    main()

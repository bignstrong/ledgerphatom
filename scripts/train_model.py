"""
Training pipeline: per signal TF (1m, 5m, 15m).

  1. Load features_{tf}.parquet
  2. Add target labels (ATR-based TP/SL, horizon per TF)
  3. Walk-forward validation per (symbol, tf)
  4. Save models + print report
  5. (Optional) LLM analysis via OpenAI (set SKIP_LLM_TRAINING_ANALYSIS=1 to skip)
"""
import logging
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ML_MIN_ROWS, ML_TF_PARAMS, OPENAI_API_KEY, SIGNAL_INTERVALS, SYMBOLS

DIRECTIONS = ["long", "short"]
from ml.labeling import add_target, get_feature_columns
from ml.train import walk_forward_train
from ml.evaluate import print_full_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPORTS_DIR = DATA_DIR / "reports"


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_reports = []

    for signal_tf in SIGNAL_INTERVALS:
        feat_path = DATA_DIR / f"features_{signal_tf}.parquet"
        if not feat_path.exists():
            logger.warning("features_%s.parquet not found, skipping TF %s", signal_tf, signal_tf)
            continue

        logger.info("===== TF: %s =====", signal_tf)
        df = pd.read_parquet(feat_path)
        logger.info("Loaded %d rows, %d columns", len(df), len(df.columns))

        tf_cfg = ML_TF_PARAMS.get(signal_tf, {})
        horizon = tf_cfg.get("horizon", 12)

        for symbol in SYMBOLS:
            df_sym = df[df["symbol"] == symbol].copy()
            if df_sym.empty:
                logger.warning("No data for %s/%s, skipping", symbol, signal_tf)
                continue

            df_sym = df_sym.sort_values("open_time").reset_index(drop=True)

            for direction in DIRECTIONS:
                logger.info("--- %s/%s %s: %d rows ---", symbol, signal_tf, direction.upper(), len(df_sym))
                df_dir = add_target(df_sym.copy(), horizon=horizon, direction=direction)
                valid_count = df_dir["target"].notna().sum()
                pos_rate = df_dir["target"].dropna().mean()
                logger.info("  Labels: %d valid, positive rate: %.3f", valid_count, pos_rate)

                if valid_count < ML_MIN_ROWS:
                    logger.warning(
                        "  Not enough labeled data (%d < %d), skipping %s/%s %s",
                        valid_count, ML_MIN_ROWS, symbol, signal_tf, direction,
                    )
                    continue

                try:
                    result = walk_forward_train(
                        df_dir, symbol=symbol, interval=signal_tf, direction=direction,
                    )
                    report = print_full_report(result)
                    key = f"{symbol}/{signal_tf}/{direction}"
                    all_reports.append((key, report))
                    report_path = REPORTS_DIR / f"report_{symbol}_{signal_tf}_{direction}.txt"
                    report_path.write_text(report, encoding="utf-8")
                    logger.info("  Report saved: %s", report_path)
                except Exception as e:
                    logger.error("  Training failed for %s/%s %s: %s", symbol, signal_tf, direction, e)

    if not all_reports:
        logger.warning("No models trained. Check data availability.")
        return

    combined = "\n\n".join(f"--- {key} ---\n{rep}" for key, rep in all_reports)
    combined_path = REPORTS_DIR / "combined_report.txt"
    combined_path.write_text(combined, encoding="utf-8")
    logger.info("Combined report: %s", combined_path)

    skip_llm = os.environ.get("SKIP_LLM_TRAINING_ANALYSIS", "").lower() in ("1", "true", "yes")
    if OPENAI_API_KEY and not skip_llm:
        logger.info("Requesting LLM analysis of training results...")
        try:
            from llm.analyst import analyze_training_report
            llm_analysis = analyze_training_report(combined)
            llm_path = REPORTS_DIR / "llm_analysis.txt"
            llm_path.write_text(llm_analysis, encoding="utf-8")
            logger.info("LLM analysis saved: %s", llm_path)
            print("\n=== LLM Analysis ===")
            print(llm_analysis)
        except Exception as e:
            logger.error("LLM analysis failed: %s", e)

    print("\n=== Training Complete ===")
    print(f"Models saved in: models/")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()

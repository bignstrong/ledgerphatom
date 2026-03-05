"""
Full pipeline: backfill → features → train → backtest → bot.

Usage:
  docker compose run --rm app python scripts/setup_and_run.py
"""
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SCRIPTS = [
    ("1/5 — Backfill (all TFs)",         "scripts/backfill.py"),
    ("2/5 — Build features (per TF)",    "scripts/build_features.py"),
    ("3/5 — Train ML models (per TF)",   "scripts/train_model.py"),
    ("4/5 — Run backtest",               "scripts/run_backtest.py"),
    ("5/5 — Start bot (Paper Trading)",  "scripts/run_bot.py"),
]


def main():
    root = Path(__file__).resolve().parent.parent

    for title, script in SCRIPTS:
        path = root / script
        logger.info("=" * 60)
        logger.info("  %s", title)
        logger.info("=" * 60)

        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(root),
        )

        is_last = script == SCRIPTS[-1][1]
        if result.returncode != 0 and not is_last:
            logger.error("FAILED at: %s (exit code %d)", title, result.returncode)
            logger.error("Fix the issue and re-run this script.")
            sys.exit(result.returncode)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()

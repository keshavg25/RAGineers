"""
Generate report figures and summary tables from SQLite experiment results.

Usage:
    python scripts/generate_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.report_generator import build_report_assets
from src.config import SystemConfig
from src.experiments.result_store import ResultStore
from src.utils.logging_config import setup_logging


def main() -> None:
    sys_cfg = SystemConfig()
    setup_logging(level=sys_cfg.log_level)

    store = ResultStore(sys_cfg.db_full_path)
    df = store.load_completed()
    if df.empty:
        print("No completed experiments found in database. Run experiments first.")
        return

    assets = build_report_assets(
        df,
        figures_dir=sys_cfg.resolve_path(sys_cfg.reports_dir) / "figures",
        tables_dir=sys_cfg.resolve_path(sys_cfg.reports_dir) / "tables",
    )
    print(f"Generated {len(assets['figures'])} figures and {len(assets['tables'])} tables.")


if __name__ == "__main__":
    main()

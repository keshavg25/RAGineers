"""Shared data loading helpers for the Streamlit dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SystemConfig
from src.experiments.result_store import ResultStore


def get_system_config() -> SystemConfig:
    return SystemConfig()


def load_results_df(completed_only: bool = False) -> pd.DataFrame:
    """Load experiment results from SQLite."""
    cfg = get_system_config()
    store = ResultStore(cfg.db_full_path)
    return store.load_completed() if completed_only else store.load_all()

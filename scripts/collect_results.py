"""
Export experiment results from SQLite to CSV and JSON and print a summary table.

Usage:
    python scripts/collect_results.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SystemConfig
from src.experiments.result_store import ResultStore


def main() -> None:
    sys_cfg = SystemConfig()
    store = ResultStore(sys_cfg.db_full_path)
    df = store.load_all()
    if df.empty:
        print("No experiment results found in database.")
        return

    csv_path = sys_cfg.results_path / "experiments_export.csv"
    json_path = sys_cfg.results_path / "experiments_export.json"
    store.export_csv(csv_path)
    store.export_json(json_path)

    cols = [
        "experiment_id",
        "experiment_group",
        "experiment_name",
        "status",
        "recall_at_k",
        "ndcg_at_k",
        "mrr",
        "retrieval_latency_median_ms",
        "memory_peak_mb",
        "index_size_bytes",
    ]
    available_cols = [c for c in cols if c in df.columns]
    print(df[available_cols].to_string(index=False))
    print(f"\nExported to:\n  - {csv_path}\n  - {json_path}")


if __name__ == "__main__":
    main()

"""
SQLite-backed experiment result storage.

Provides :class:`ResultStore` for persisting experiment configurations,
metrics, and system measurements.  Every experiment run writes one row;
the store supports querying, filtering, and CSV/JSON export.

Usage::

    from src.experiments.result_store import ResultStore

    store = ResultStore("experiments/results/experiments.db")
    store.save_result(result_dict)
    df = store.load_all()
    store.export_csv("results.csv")
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# ── Schema ────────────────────────────────────────────────────────────────

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS experiment_results (
    -- Identity
    experiment_id       TEXT PRIMARY KEY,
    experiment_name     TEXT NOT NULL,
    experiment_group    TEXT DEFAULT '',
    description         TEXT DEFAULT '',

    -- Configuration
    dataset_id          TEXT DEFAULT 'scifact',
    chunk_size          INTEGER,
    chunk_overlap       INTEGER,
    embedding_model     TEXT,
    embedding_dimension INTEGER,
    vector_precision    TEXT,
    index_type          TEXT,
    top_k               INTEGER,
    llm_model           TEXT,
    random_seed         INTEGER DEFAULT 42,

    -- Corpus stats
    num_documents       INTEGER,
    num_chunks          INTEGER,
    num_queries         INTEGER,

    -- Timing (seconds unless noted)
    embedding_time_s    REAL,
    index_build_time_s  REAL,

    -- Retrieval metrics (averaged over all queries)
    recall_at_k         REAL,
    precision_at_k      REAL,
    mrr                 REAL,
    ndcg_at_k           REAL,

    -- Latency (milliseconds)
    retrieval_latency_median_ms  REAL,
    retrieval_latency_p50_ms     REAL,
    retrieval_latency_p95_ms     REAL,
    e2e_latency_median_ms        REAL,
    e2e_latency_p50_ms           REAL,
    e2e_latency_p95_ms           REAL,

    -- Answer quality (1-5 scale)
    faithfulness_score  REAL,
    correctness_score   REAL,
    relevance_score     REAL,

    -- System resources
    memory_peak_mb      REAL,
    gpu_memory_peak_mb  REAL,
    index_size_bytes    INTEGER,
    throughput_qps      REAL,
    cpu_utilization_pct REAL,

    -- Full config and hardware as JSON blobs
    full_config_json    TEXT,
    hardware_info_json  TEXT,

    -- Status
    status              TEXT DEFAULT 'pending'
                        CHECK(status IN (
                            'pending', 'running', 'completed',
                            'failed', 'skipped'
                        )),
    error_message       TEXT DEFAULT '',
    num_errors          INTEGER DEFAULT 0,

    -- Timestamps
    started_at          TEXT,
    completed_at        TEXT,
    created_at          TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
"""

CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_experiment_group
    ON experiment_results(experiment_group);
CREATE INDEX IF NOT EXISTS idx_status
    ON experiment_results(status);
CREATE INDEX IF NOT EXISTS idx_embedding_model
    ON experiment_results(embedding_model);
"""


class ResultStore:
    """
    SQLite-backed storage for experiment results.

    Parameters
    ----------
    db_path : str or Path
        Path to the SQLite database file.  Created if it does not exist.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        logger.info("ResultStore initialised at %s", self.db_path)

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with self._get_conn() as conn:
            conn.executescript(CREATE_TABLE_SQL)
            conn.executescript(CREATE_INDEX_SQL)

    # ── Write ─────────────────────────────────────────────────────────

    def save_result(self, result: dict[str, Any]) -> None:
        """
        Insert or replace a single experiment result.

        Parameters
        ----------
        result : dict
            Keys should match column names.  ``full_config_json`` and
            ``hardware_info_json`` are automatically JSON-serialised if
            passed as dicts.
        """
        # JSON-encode nested dicts
        for json_col in ("full_config_json", "hardware_info_json"):
            if json_col in result and isinstance(result[json_col], dict):
                result[json_col] = json.dumps(result[json_col])

        columns = ", ".join(result.keys())
        placeholders = ", ".join(f":{k}" for k in result.keys())

        sql = f"""
            INSERT OR REPLACE INTO experiment_results ({columns})
            VALUES ({placeholders})
        """
        with self._get_conn() as conn:
            conn.execute(sql, result)

        logger.info(
            "Saved result for experiment %s (status=%s)",
            result.get("experiment_id", "?"),
            result.get("status", "?"),
        )

    def update_status(
        self,
        experiment_id: str,
        status: str,
        error_message: str = "",
    ) -> None:
        """Update the status of an experiment."""
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE experiment_results
                SET status = ?, error_message = ?,
                    completed_at = CASE WHEN ? IN ('completed','failed')
                        THEN strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                        ELSE completed_at END
                WHERE experiment_id = ?
                """,
                (status, error_message, status, experiment_id),
            )

    # ── Read ──────────────────────────────────────────────────────────

    def load_all(self) -> pd.DataFrame:
        """Load all experiment results as a pandas DataFrame."""
        with self._get_conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM experiment_results ORDER BY created_at", conn
            )

    def load_by_group(self, group: str) -> pd.DataFrame:
        """Load results for a specific experiment group (A, B, C, etc.)."""
        with self._get_conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM experiment_results WHERE experiment_group = ? "
                "ORDER BY experiment_id",
                conn,
                params=(group,),
            )

    def load_completed(self) -> pd.DataFrame:
        """Load only completed experiment results."""
        with self._get_conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM experiment_results WHERE status = 'completed' "
                "ORDER BY experiment_id",
                conn,
            )

    def get_result(self, experiment_id: str) -> Optional[dict[str, Any]]:
        """Load a single result by experiment ID."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM experiment_results WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        if row is None:
            return None
        return dict(row)

    def experiment_exists(self, experiment_id: str) -> bool:
        """Check whether an experiment has already been recorded."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM experiment_results WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        return row is not None

    def get_pending_experiments(self) -> list[str]:
        """Return experiment IDs that are pending or failed."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT experiment_id FROM experiment_results "
                "WHERE status IN ('pending', 'failed') "
                "ORDER BY experiment_id"
            ).fetchall()
        return [row["experiment_id"] for row in rows]

    # ── Export ────────────────────────────────────────────────────────

    def export_csv(self, path: str | Path) -> Path:
        """Export all results to a CSV file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.load_all()
        df.to_csv(path, index=False)
        logger.info("Exported %d results to %s", len(df), path)
        return path

    def export_json(self, path: str | Path) -> Path:
        """Export all results to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.load_all()
        df.to_json(path, orient="records", indent=2)
        logger.info("Exported %d results to %s", len(df), path)
        return path

    # ── Utilities ─────────────────────────────────────────────────────

    def count(self, status: Optional[str] = None) -> int:
        """Count results, optionally filtered by status."""
        with self._get_conn() as conn:
            if status:
                row = conn.execute(
                    "SELECT COUNT(*) as n FROM experiment_results WHERE status = ?",
                    (status,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) as n FROM experiment_results"
                ).fetchone()
        return row["n"]

    def summary(self) -> dict[str, int]:
        """Return a status summary: {status: count}."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as n FROM experiment_results "
                "GROUP BY status"
            ).fetchall()
        return {row["status"]: row["n"] for row in rows}

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete a single experiment result. Returns True if deleted."""
        with self._get_conn() as conn:
            cursor = conn.execute(
                "DELETE FROM experiment_results WHERE experiment_id = ?",
                (experiment_id,),
            )
        return cursor.rowcount > 0

    def reset(self) -> None:
        """Delete ALL experiment results. Use with caution."""
        with self._get_conn() as conn:
            conn.execute("DELETE FROM experiment_results")
        logger.warning("All experiment results deleted from %s", self.db_path)

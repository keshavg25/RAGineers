"""
Tests for the experiment result store (SQLite backend).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.experiments.result_store import ResultStore


@pytest.fixture
def store(tmp_dir: Path) -> ResultStore:
    """Create a temporary ResultStore."""
    return ResultStore(tmp_dir / "test.db")


@pytest.fixture
def sample_result() -> dict:
    """A minimal valid experiment result."""
    return {
        "experiment_id": "A1",
        "experiment_name": "chunk_128",
        "experiment_group": "A",
        "chunk_size": 128,
        "chunk_overlap": 25,
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "embedding_dimension": 768,
        "vector_precision": "float32",
        "index_type": "Flat",
        "top_k": 5,
        "num_chunks": 1500,
        "num_queries": 300,
        "recall_at_k": 0.72,
        "precision_at_k": 0.45,
        "mrr": 0.68,
        "ndcg_at_k": 0.65,
        "retrieval_latency_median_ms": 1.2,
        "memory_peak_mb": 512.0,
        "index_size_bytes": 4608000,
        "status": "completed",
        "full_config_json": {"test": True},
        "hardware_info_json": {"cpu": "i9-14900K"},
    }


class TestResultStore:
    """Tests for ResultStore CRUD operations."""

    def test_create_store(self, store: ResultStore):
        assert store.db_path.exists()

    def test_save_and_load(self, store: ResultStore, sample_result: dict):
        store.save_result(sample_result)
        result = store.get_result("A1")
        assert result is not None
        assert result["experiment_name"] == "chunk_128"
        assert result["recall_at_k"] == 0.72

    def test_save_duplicate_replaces(self, store: ResultStore, sample_result: dict):
        store.save_result(sample_result)
        sample_result["recall_at_k"] = 0.80
        store.save_result(sample_result)
        result = store.get_result("A1")
        assert result["recall_at_k"] == 0.80

    def test_load_all_dataframe(self, store: ResultStore, sample_result: dict):
        store.save_result(sample_result)
        df = store.load_all()
        assert len(df) == 1
        assert "experiment_id" in df.columns

    def test_load_by_group(self, store: ResultStore, sample_result: dict):
        store.save_result(sample_result)
        df = store.load_by_group("A")
        assert len(df) == 1
        df_empty = store.load_by_group("B")
        assert len(df_empty) == 0

    def test_count(self, store: ResultStore, sample_result: dict):
        assert store.count() == 0
        store.save_result(sample_result)
        assert store.count() == 1
        assert store.count("completed") == 1
        assert store.count("failed") == 0

    def test_summary(self, store: ResultStore, sample_result: dict):
        store.save_result(sample_result)
        s = store.summary()
        assert s == {"completed": 1}

    def test_update_status(self, store: ResultStore, sample_result: dict):
        sample_result["status"] = "running"
        store.save_result(sample_result)
        store.update_status("A1", "failed", "Out of memory")
        result = store.get_result("A1")
        assert result["status"] == "failed"
        assert result["error_message"] == "Out of memory"

    def test_delete(self, store: ResultStore, sample_result: dict):
        store.save_result(sample_result)
        assert store.delete_experiment("A1")
        assert store.get_result("A1") is None

    def test_export_csv(self, store: ResultStore, sample_result: dict, tmp_dir: Path):
        store.save_result(sample_result)
        path = store.export_csv(tmp_dir / "export.csv")
        assert path.exists()
        content = path.read_text()
        assert "A1" in content

    def test_export_json(self, store: ResultStore, sample_result: dict, tmp_dir: Path):
        store.save_result(sample_result)
        path = store.export_json(tmp_dir / "export.json")
        assert path.exists()

    def test_experiment_exists(self, store: ResultStore, sample_result: dict):
        assert not store.experiment_exists("A1")
        store.save_result(sample_result)
        assert store.experiment_exists("A1")

    def test_reset(self, store: ResultStore, sample_result: dict):
        store.save_result(sample_result)
        store.reset()
        assert store.count() == 0

"""Tests for experiment config generator, single runner, and batch resumption."""

from __future__ import annotations

import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.config import ChunkingConfig, ExperimentConfig, RetrievalConfig
from src.experiments.batch_runner import BatchRunner
from src.experiments.config_generator import generate_experiment_configs
from src.experiments.result_store import ResultStore
from src.experiments.runner import ExperimentRunner
from src.ingestion.loader import Document, Query


class _FastEmbedder:
    def __init__(self, config=None):
        self.dimension = 64

    def embed_chunks(self, chunks, show_progress=False):
        return self._encode([c.text for c in chunks])

    def embed_query(self, query):
        return self._encode([query])

    def _encode(self, texts):
        vecs = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                idx = zlib.crc32(tok.strip("?.,!").encode("utf-8")) % self.dimension
                vecs[i, idx] += 1.0
            n = np.linalg.norm(vecs[i])
            if n > 0:
                vecs[i] /= n
        return vecs


class TestConfigGenerator:
    def test_generates_all_25_configs(self, project_root: Path):
        configs = generate_experiment_configs(
            baseline_path=project_root / "configs/baseline.yaml",
            experiments_path=project_root / "configs/experiments.yaml",
            include_stretch=True,
        )
        assert len(configs) == 25
        ids = {c.experiment_id for c in configs}
        assert {"A1", "B2", "C5", "D3", "E2", "F4"}.issubset(ids)

    def test_filter_by_group_and_exclude_stretch(self, project_root: Path):
        configs = generate_experiment_configs(
            baseline_path=project_root / "configs/baseline.yaml",
            experiments_path=project_root / "configs/experiments.yaml",
            include_stretch=False,
        )
        assert len(configs) == 21
        group_a = generate_experiment_configs(
            baseline_path=project_root / "configs/baseline.yaml",
            experiments_path=project_root / "configs/experiments.yaml",
            groups=["A"],
        )
        assert [c.experiment_id for c in group_a] == ["A1", "A2", "A3", "A4"]


class TestExperimentAndBatchRunner:
    def test_runner_and_batch_resumption(
        self, tmp_dir: Path, sample_documents, sample_queries, sample_qrels
    ):
        docs = [Document(doc_id=d["_id"], title=d["title"], text=d["text"]) for d in sample_documents]
        queries = [Query(query_id=q["_id"], text=q["text"]) for q in sample_queries]

        cfg1 = ExperimentConfig(
            experiment_id="T1",
            experiment_name="t1",
            experiment_group="T",
            chunking=ChunkingConfig(chunk_size=128, chunk_overlap=20),
            retrieval=RetrievalConfig(top_k=2),
            num_runs=1,
            warmup_runs=0,
        )
        cfg2 = ExperimentConfig(
            experiment_id="T2",
            experiment_name="t2",
            experiment_group="T",
            chunking=ChunkingConfig(chunk_size=256, chunk_overlap=50),
            retrieval=RetrievalConfig(top_k=2),
            num_runs=1,
            warmup_runs=0,
        )

        store = ResultStore(tmp_dir / "exp.db")
        runner = ExperimentRunner(index_dir=tmp_dir / "indexes", evaluate_answers=False)

        with patch("src.rag.pipeline.Embedder", _FastEmbedder):
            batch = BatchRunner(runner=runner, store=store)
            results = batch.run_batch([cfg1, cfg2], docs, queries, sample_qrels, resume=True)
            assert len(results) == 2
            assert all(r["status"] == "completed" for r in results)
            assert results[0]["recall_at_k"] >= 0.0
            assert results[0]["index_size_bytes"] > 0

            # Second run with resume=True should skip both without calling runner.run
            with patch.object(runner, "run", side_effect=AssertionError("Should be skipped")):
                resumed = batch.run_batch([cfg1, cfg2], docs, queries, sample_qrels, resume=True)
                assert len(resumed) == 2

    def test_runner_records_failure_gracefully(self, tmp_dir: Path, sample_queries, sample_qrels):
        queries = [Query(query_id=q["_id"], text=q["text"]) for q in sample_queries]
        cfg = ExperimentConfig(experiment_id="FAIL1", experiment_name="fail")
        runner = ExperimentRunner(index_dir=tmp_dir / "indexes")
        # Empty docs triggers ValueError inside ingest(), which runner catches
        record = runner.run(cfg, [], queries, sample_qrels)
        assert record["status"] == "failed"
        assert "No non-empty chunks" in record["error_message"]

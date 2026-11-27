"""
Tests for configuration models.

Validates that Pydantic config models enforce constraints, compute
derived properties correctly, and serialise/deserialise properly.
"""

from __future__ import annotations

import pytest

from src.config import (
    ChunkingConfig,
    EmbeddingConfig,
    EmbeddingModelName,
    ExperimentConfig,
    IndexType,
    RetrievalConfig,
    VectorPrecision,
)


class TestChunkingConfig:
    """Tests for ChunkingConfig validation."""

    def test_defaults(self):
        cfg = ChunkingConfig()
        assert cfg.chunk_size == 256
        assert cfg.chunk_overlap == 50

    def test_overlap_less_than_size(self):
        """Overlap must be strictly less than chunk_size."""
        with pytest.raises(ValueError, match="chunk_overlap"):
            ChunkingConfig(chunk_size=128, chunk_overlap=128)

    def test_overlap_greater_than_size(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            ChunkingConfig(chunk_size=100, chunk_overlap=200)

    def test_min_chunk_size(self):
        with pytest.raises(ValueError):
            ChunkingConfig(chunk_size=10)  # below ge=64

    def test_valid_config(self):
        cfg = ChunkingConfig(chunk_size=512, chunk_overlap=100)
        assert cfg.chunk_size == 512
        assert cfg.chunk_overlap == 100


class TestEmbeddingConfig:
    """Tests for EmbeddingConfig properties."""

    def test_native_dimensions(self):
        for model, expected_dim in [
            (EmbeddingModelName.MINILM, 384),
            (EmbeddingModelName.BGE_BASE, 768),
            (EmbeddingModelName.E5_LARGE, 1024),
        ]:
            cfg = EmbeddingConfig(model_name=model)
            assert cfg.native_dimension == expected_dim

    def test_effective_dimension_native(self):
        cfg = EmbeddingConfig(model_name=EmbeddingModelName.BGE_BASE)
        assert cfg.effective_dimension == 768

    def test_effective_dimension_pca(self):
        cfg = EmbeddingConfig(
            model_name=EmbeddingModelName.BGE_BASE,
            dimension=384,
        )
        assert cfg.effective_dimension == 384

    def test_query_prefix_minilm(self):
        cfg = EmbeddingConfig(model_name=EmbeddingModelName.MINILM)
        assert cfg.query_prefix == ""

    def test_query_prefix_e5(self):
        cfg = EmbeddingConfig(model_name=EmbeddingModelName.E5_LARGE)
        assert cfg.query_prefix == "query: "
        assert cfg.passage_prefix == "passage: "

    def test_query_prefix_bge(self):
        cfg = EmbeddingConfig(model_name=EmbeddingModelName.BGE_BASE)
        assert cfg.query_prefix == "Represent this sentence: "


class TestRetrievalConfig:
    """Tests for RetrievalConfig."""

    def test_defaults(self):
        cfg = RetrievalConfig()
        assert cfg.index_type == IndexType.FLAT
        assert cfg.vector_precision == VectorPrecision.FLOAT32
        assert cfg.top_k == 5

    def test_top_k_bounds(self):
        with pytest.raises(ValueError):
            RetrievalConfig(top_k=0)
        with pytest.raises(ValueError):
            RetrievalConfig(top_k=200)


class TestExperimentConfig:
    """Tests for ExperimentConfig."""

    def test_config_fingerprint(self):
        cfg = ExperimentConfig(
            experiment_id="A2",
            experiment_name="chunk_256",
        )
        fp = cfg.config_fingerprint()
        assert "chunk256" in fp
        assert "bge-base-en-v1.5" in fp
        assert "k5" in fp

    def test_full_config_serialises(self):
        cfg = ExperimentConfig(
            experiment_id="B1",
            experiment_name="minilm_test",
            embedding=EmbeddingConfig(model_name=EmbeddingModelName.MINILM),
        )
        d = cfg.model_dump()
        assert d["experiment_id"] == "B1"
        assert d["embedding"]["model_name"] == "all-MiniLM-L6-v2"

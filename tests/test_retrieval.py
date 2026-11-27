"""Tests for FAISS index building, precision modes, persistence, and search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.chunking.chunker import Chunk
from src.config import IndexType, RetrievalConfig, VectorPrecision
from src.retrieval.index_builder import VectorIndexBuilder
from src.retrieval.searcher import VectorSearcher


@pytest.fixture
def synthetic_chunks_and_vectors():
    rng = np.random.default_rng(42)
    n, dim = 40, 32
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chunks = [
        Chunk(
            chunk_id=f"doc{i // 2}__chunk_{i % 2}",
            doc_id=f"doc{i // 2}",
            text=f"Sample chunk text {i}",
            token_count=5,
            chunk_index=i % 2,
        )
        for i in range(n)
    ]
    return chunks, vectors


class TestVectorIndexAndSearch:
    @pytest.mark.parametrize(
        "index_type",
        [IndexType.FLAT, IndexType.FLAT_IP, IndexType.HNSW, IndexType.IVF_FLAT, IndexType.IVF_SQ8],
    )
    def test_build_and_search_all_index_types(self, synthetic_chunks_and_vectors, index_type):
        chunks, vectors = synthetic_chunks_and_vectors
        cfg = RetrievalConfig(index_type=index_type, top_k=3, nprobe=4)
        builder = VectorIndexBuilder(cfg)
        index = builder.build(vectors, chunks)
        searcher = VectorSearcher(index, chunks)

        # Querying with exact vector 0 should return chunk 0 at rank 1 for exact/HNSW
        hits = searcher.search(vectors[0], top_k=3)
        assert len(hits) == 3
        assert hits[0].rank == 1
        assert hits[0].score > 0.0
        if index_type in (IndexType.FLAT, IndexType.FLAT_IP, IndexType.HNSW):
            assert hits[0].chunk.chunk_id == chunks[0].chunk_id

    @pytest.mark.parametrize(
        "precision",
        [VectorPrecision.FLOAT32, VectorPrecision.FLOAT16, VectorPrecision.INT8],
    )
    def test_vector_precisions(self, synthetic_chunks_and_vectors, precision):
        chunks, vectors = synthetic_chunks_and_vectors
        cfg = RetrievalConfig(index_type=IndexType.FLAT, vector_precision=precision, top_k=2)
        index = VectorIndexBuilder(cfg).build(vectors, chunks)
        searcher = VectorSearcher(index, chunks)

        hits = searcher.search(vectors[5], top_k=2)
        assert len(hits) == 2
        assert hits[0].chunk.chunk_id == chunks[5].chunk_id

    def test_save_and_load_index(self, synthetic_chunks_and_vectors, tmp_dir: Path):
        chunks, vectors = synthetic_chunks_and_vectors
        cfg = RetrievalConfig(index_type=IndexType.FLAT, top_k=2)
        index = VectorIndexBuilder(cfg).build(vectors, chunks)

        meta = VectorIndexBuilder.save(index, chunks, tmp_dir, name="test_idx")
        assert meta["index_size_bytes"] > 0

        loaded_idx, loaded_chunks = VectorIndexBuilder.load(tmp_dir, name="test_idx")
        assert loaded_idx.ntotal == len(chunks)
        assert len(loaded_chunks) == len(chunks)

    def test_aggregate_to_doc_scores(self, synthetic_chunks_and_vectors):
        chunks, vectors = synthetic_chunks_and_vectors
        index = VectorIndexBuilder(RetrievalConfig(top_k=5)).build(vectors, chunks)
        searcher = VectorSearcher(index, chunks)
        hits = searcher.search(vectors[0], top_k=5)
        doc_scores = VectorSearcher.aggregate_to_doc_scores(hits)
        assert chunks[0].doc_id in doc_scores

"""
Shared pytest fixtures for the RAG Quality-Efficiency Frontier project.

These fixtures provide common test data, temporary directories, and
mock configurations used across all test modules.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Generator

import pytest

from src.config import (
    ChunkingConfig,
    EmbeddingConfig,
    EmbeddingModelName,
    ExperimentConfig,
    IndexType,
    LLMBackend,
    LLMConfig,
    RetrievalConfig,
    SystemConfig,
    VectorPrecision,
)


# ── Paths ─────────────────────────────────────────────────────────────────

@pytest.fixture
def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def tmp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory, cleaned up after test."""
    with tempfile.TemporaryDirectory(prefix="rag_test_") as d:
        yield Path(d)


# ── Sample Data ───────────────────────────────────────────────────────────

@pytest.fixture
def sample_documents() -> list[dict]:
    """Small set of documents for testing ingestion and chunking."""
    return [
        {
            "_id": "doc1",
            "title": "Machine Learning Basics",
            "text": (
                "Machine learning is a subset of artificial intelligence "
                "that focuses on building systems that learn from data. "
                "These systems can identify patterns and make decisions "
                "with minimal human intervention. Supervised learning, "
                "unsupervised learning, and reinforcement learning are "
                "the three main types of machine learning."
            ),
        },
        {
            "_id": "doc2",
            "title": "Neural Networks",
            "text": (
                "Neural networks are computing systems inspired by "
                "biological neural networks in the brain. They consist "
                "of layers of interconnected nodes that process information. "
                "Deep learning uses neural networks with many layers to "
                "learn complex patterns from large amounts of data."
            ),
        },
        {
            "_id": "doc3",
            "title": "Information Retrieval",
            "text": (
                "Information retrieval is the process of obtaining "
                "relevant information from a collection of resources. "
                "Modern IR systems use vector representations and "
                "similarity search to find documents that match a query. "
                "Evaluation metrics include precision, recall, and "
                "normalized discounted cumulative gain."
            ),
        },
    ]


@pytest.fixture
def sample_queries() -> list[dict]:
    """Small set of queries with known relevant documents."""
    return [
        {"_id": "q1", "text": "What are the types of machine learning?"},
        {"_id": "q2", "text": "How do neural networks work?"},
        {"_id": "q3", "text": "What metrics are used in information retrieval?"},
    ]


@pytest.fixture
def sample_qrels() -> dict[str, dict[str, int]]:
    """
    Ground-truth relevance judgments for sample queries.

    Format: {query_id: {doc_id: relevance_score}}
    """
    return {
        "q1": {"doc1": 1},
        "q2": {"doc2": 1},
        "q3": {"doc3": 1},
    }


@pytest.fixture
def sample_retrieved() -> dict[str, dict[str, float]]:
    """
    Sample retrieval results (simulated search output).

    Format: {query_id: {doc_id: similarity_score}}
    """
    return {
        "q1": {"doc1": 0.95, "doc3": 0.60, "doc2": 0.45},
        "q2": {"doc2": 0.92, "doc1": 0.55, "doc3": 0.40},
        "q3": {"doc3": 0.88, "doc1": 0.50, "doc2": 0.48},
    }


# ── Configurations ────────────────────────────────────────────────────────

@pytest.fixture
def baseline_chunking_config() -> ChunkingConfig:
    """Baseline chunking configuration."""
    return ChunkingConfig(chunk_size=256, chunk_overlap=50)


@pytest.fixture
def baseline_embedding_config() -> EmbeddingConfig:
    """Baseline embedding configuration (uses smallest model for speed)."""
    return EmbeddingConfig(
        model_name=EmbeddingModelName.MINILM,
        device="cpu",
        batch_size=8,
    )


@pytest.fixture
def baseline_retrieval_config() -> RetrievalConfig:
    """Baseline retrieval configuration."""
    return RetrievalConfig(
        index_type=IndexType.FLAT,
        vector_precision=VectorPrecision.FLOAT32,
        top_k=5,
    )


@pytest.fixture
def baseline_experiment_config() -> ExperimentConfig:
    """
    Complete baseline experiment configuration.

    Uses the smallest embedding model and CPU for fast test execution.
    """
    return ExperimentConfig(
        experiment_id="TEST_01",
        experiment_name="test_baseline",
        experiment_group="TEST",
        description="Pytest baseline configuration",
        chunking=ChunkingConfig(chunk_size=128, chunk_overlap=25),
        embedding=EmbeddingConfig(
            model_name=EmbeddingModelName.MINILM,
            device="cpu",
            batch_size=8,
        ),
        retrieval=RetrievalConfig(
            index_type=IndexType.FLAT,
            top_k=3,
        ),
        llm=LLMConfig(
            backend=LLMBackend.OLLAMA,
            model="llama3.2:1b",  # smallest model for tests
            temperature=0.0,
            max_tokens=64,
        ),
        num_queries=3,
        num_runs=1,
        warmup_runs=0,
        random_seed=42,
    )


# ── Temporary File Helpers ────────────────────────────────────────────────

@pytest.fixture
def sample_corpus_jsonl(tmp_dir: Path, sample_documents: list[dict]) -> Path:
    """Write sample documents to a temporary JSONL file."""
    path = tmp_dir / "corpus.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for doc in sample_documents:
            f.write(json.dumps(doc) + "\n")
    return path


@pytest.fixture
def sample_queries_jsonl(tmp_dir: Path, sample_queries: list[dict]) -> Path:
    """Write sample queries to a temporary JSONL file."""
    path = tmp_dir / "queries.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for q in sample_queries:
            f.write(json.dumps(q) + "\n")
    return path


@pytest.fixture
def sample_qrels_tsv(tmp_dir: Path, sample_qrels: dict) -> Path:
    """Write sample qrels to a temporary TSV file."""
    path = tmp_dir / "qrels.tsv"
    with open(path, "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, docs in sample_qrels.items():
            for did, score in docs.items():
                f.write(f"{qid}\t{did}\t{score}\n")
    return path

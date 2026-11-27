"""
Configuration models for the RAG Quality–Efficiency Frontier project.

All experiment configurations, model definitions, and system settings
are defined as Pydantic models for type safety, validation, and
serialisation.  Import the models you need::

    from src.config import ExperimentConfig, SystemConfig

The ``SystemConfig`` class reads defaults from ``.env`` via
``pydantic-settings`` and can be overridden at construction time.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


# ── Enumerations ─────────────────────────────────────────────────────────

class EmbeddingModelName(str, Enum):
    """Supported embedding models."""
    MINILM = "all-MiniLM-L6-v2"
    BGE_BASE = "BAAI/bge-base-en-v1.5"
    E5_LARGE = "intfloat/e5-large-v2"


class IndexType(str, Enum):
    """FAISS index factory strings."""
    FLAT = "Flat"
    FLAT_IP = "FlatIP"
    HNSW = "HNSW32"
    IVF_FLAT = "IVF256,Flat"
    IVF_SQ8 = "IVF256,SQ8"


class VectorPrecision(str, Enum):
    """Vector storage precision."""
    FLOAT32 = "float32"
    FLOAT16 = "float16"
    INT8 = "int8"


class LLMBackend(str, Enum):
    """LLM inference backend."""
    OLLAMA = "ollama"
    SHESHNAG = "sheshnag"
    OPENAI = "openai"


# ── Component Configs ────────────────────────────────────────────────────

class ChunkingConfig(BaseModel):
    """Document chunking parameters."""
    chunk_size: int = Field(
        256, ge=64, le=4096,
        description="Chunk size in tokens",
    )
    chunk_overlap: int = Field(
        50, ge=0,
        description="Overlap between consecutive chunks in tokens",
    )
    tokenizer: str = Field(
        "cl100k_base",
        description="tiktoken encoding name for token counting",
    )

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_less_than_size(cls, v: int, info: Any) -> int:
        size = info.data.get("chunk_size", 256)
        if v >= size:
            raise ValueError(
                f"chunk_overlap ({v}) must be less than chunk_size ({size})"
            )
        return v


class EmbeddingConfig(BaseModel):
    """Embedding model and generation parameters."""
    model_name: EmbeddingModelName = EmbeddingModelName.BGE_BASE
    dimension: Optional[int] = Field(
        None,
        description="Target dimension (None = native). Set to reduce via PCA.",
    )
    batch_size: int = Field(64, ge=1, le=1024)
    normalize: bool = True
    device: str = Field(
        "auto",
        description="'cuda', 'cpu', or 'auto' (pick GPU if available)",
    )

    @property
    def native_dimension(self) -> int:
        """Return the native output dimension for the selected model."""
        dims = {
            EmbeddingModelName.MINILM: 384,
            EmbeddingModelName.BGE_BASE: 768,
            EmbeddingModelName.E5_LARGE: 1024,
        }
        return dims[self.model_name]

    @property
    def effective_dimension(self) -> int:
        """Dimension actually used (native or PCA-reduced)."""
        return self.dimension if self.dimension is not None else self.native_dimension

    @property
    def query_prefix(self) -> str:
        """Model-specific query prefix."""
        prefixes = {
            EmbeddingModelName.MINILM: "",
            EmbeddingModelName.BGE_BASE: "Represent this sentence: ",
            EmbeddingModelName.E5_LARGE: "query: ",
        }
        return prefixes[self.model_name]

    @property
    def passage_prefix(self) -> str:
        """Model-specific passage/document prefix."""
        prefixes = {
            EmbeddingModelName.MINILM: "",
            EmbeddingModelName.BGE_BASE: "",
            EmbeddingModelName.E5_LARGE: "passage: ",
        }
        return prefixes[self.model_name]


class RetrievalConfig(BaseModel):
    """FAISS retrieval parameters."""
    index_type: IndexType = IndexType.FLAT
    vector_precision: VectorPrecision = VectorPrecision.FLOAT32
    top_k: int = Field(5, ge=1, le=100)
    nprobe: int = Field(
        16, ge=1,
        description="Number of clusters to probe (IVF only)",
    )
    hnsw_ef_search: int = Field(
        64, ge=16,
        description="Exploration factor for HNSW search",
    )
    hnsw_ef_construction: int = Field(
        200, ge=16,
        description="Exploration factor for HNSW construction",
    )


class LLMConfig(BaseModel):
    """LLM inference configuration."""
    backend: LLMBackend = LLMBackend.OLLAMA
    model: str = "llama3.1:8b"
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(512, ge=1, le=4096)
    seed: int = 42
    base_url: str = "http://localhost:11434/v1"
    api_key: str = ""


# ── Experiment Config ────────────────────────────────────────────────────

class ExperimentConfig(BaseModel):
    """
    Complete configuration for a single experiment run.

    Every parameter that could affect the results is captured here so
    that any experiment can be reproduced exactly.
    """
    experiment_id: str = Field(..., description="Unique identifier, e.g. 'A1'")
    experiment_name: str = Field(
        ..., description="Human-readable name, e.g. 'chunk_128'"
    )
    experiment_group: str = Field(
        "", description="Experiment group: A, B, C, D, E, or F"
    )
    description: str = ""

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    num_queries: Optional[int] = Field(
        None,
        description="Number of evaluation queries (None = all available)",
    )
    corpus_multiplier: int = Field(
        1, ge=1,
        description="Corpus replication factor for scalability experiments (Exp F)",
    )
    num_runs: int = Field(
        3, ge=1,
        description="Repetitions for latency measurements",
    )
    warmup_runs: int = Field(
        1, ge=0,
        description="Warm-up runs before measurement begins",
    )
    random_seed: int = 42

    def config_fingerprint(self) -> str:
        """Return a compact string summarising the key variables."""
        return (
            f"chunk{self.chunking.chunk_size}"
            f"_emb-{self.embedding.model_name.value.split('/')[-1]}"
            f"_dim{self.embedding.effective_dimension}"
            f"_k{self.retrieval.top_k}"
            f"_{self.retrieval.vector_precision.value}"
            f"_{self.retrieval.index_type.value}"
        )


# ── System Config (reads .env) ──────────────────────────────────────────

class SystemConfig(BaseSettings):
    """
    System-level paths, hardware flags, and service URLs.

    Reads from environment variables prefixed with ``RAG_`` and falls
    back to ``.env`` file.  Example::

        config = SystemConfig()          # reads .env
        config = SystemConfig(use_gpu=False)  # override
    """

    # Paths (relative to project root)
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = Path("data")
    index_dir: Path = Path("indexes")
    results_dir: Path = Path("experiments/results")
    configs_dir: Path = Path("experiments/configurations")
    reports_dir: Path = Path("reports")
    db_path: Path = Path("experiments/results/experiments.db")
    log_level: str = "INFO"
    log_file: Optional[Path] = Path("logs/experiment.log")

    # Hardware
    use_gpu: bool = True
    gpu_device: int = 0

    # Ollama
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1:8b"

    # Sheshnag
    sheshnag_base_url: str = "https://sheshnag.dau.ac.in/v1"
    sheshnag_api_key: str = ""

    model_config = {
        "env_file": ".env",
        "env_prefix": "RAG_",
        "extra": "ignore",
    }

    def resolve_path(self, relative: str | Path) -> Path:
        """Resolve a relative path against the project root."""
        p = Path(relative)
        if p.is_absolute():
            return p
        return self.project_root / p

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def index_path(self) -> Path:
        return self.resolve_path(self.index_dir)

    @property
    def results_path(self) -> Path:
        return self.resolve_path(self.results_dir)

    @property
    def db_full_path(self) -> Path:
        return self.resolve_path(self.db_path)

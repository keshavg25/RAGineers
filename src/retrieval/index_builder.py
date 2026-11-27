"""
FAISS index construction, precision conversion, and persistence.

Supports:
- Index types: ``Flat``, ``FlatIP``, ``HNSW32``, ``IVF256,Flat``, ``IVF256,SQ8``
- Vector precisions: ``float32``, ``float16``, ``int8`` (ScalarQuantizer)
- Saving/loading both the FAISS index and aligned chunk metadata.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.chunking.chunker import Chunk
from src.config import IndexType, RetrievalConfig, VectorPrecision
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def apply_precision_to_vectors(
    vectors: np.ndarray, precision: VectorPrecision
) -> np.ndarray:
    """
    Simulate precision loss for ``float16`` by casting and upcasting to
    ``float32`` (FAISS operates on float32 arrays for Flat/HNSW inputs),
    while ``int8`` is handled natively via FAISS ``ScalarQuantizer``.
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if precision == VectorPrecision.FLOAT16:
        return vectors.astype(np.float16).astype(np.float32)
    return vectors


class VectorIndexBuilder:
    """
    Builds, saves, and loads FAISS indices paired with chunk metadata.
    """

    def __init__(self, config: RetrievalConfig | None = None) -> None:
        self.config = config or RetrievalConfig()

    def build(
        self,
        vectors: np.ndarray,
        chunks: list[Chunk],
    ) -> faiss.Index:
        """
        Construct a FAISS index from ``(N, D)`` vectors and aligned chunks.
        """
        if len(vectors) != len(chunks):
            raise ValueError(
                f"Vector count ({len(vectors)}) does not match chunk count ({len(chunks)})."
            )
        if len(vectors) == 0:
            raise ValueError("Cannot build a FAISS index from 0 vectors.")

        n_vectors, dim = vectors.shape
        vecs = apply_precision_to_vectors(vectors, self.config.vector_precision)
        index = self._create_index(dim=dim, n_vectors=n_vectors)

        if not index.is_trained:
            logger.info("Training FAISS index (%s) on %d vectors", self.config.index_type.value, n_vectors)
            index.train(vecs)

        index.add(vecs)
        self._configure_search_params(index)

        logger.info(
            "Built FAISS index (%s, precision=%s): %d vectors, dim=%d",
            self.config.index_type.value,
            self.config.vector_precision.value,
            index.ntotal,
            dim,
        )
        return index

    def _create_index(self, dim: int, n_vectors: int) -> faiss.Index:
        """Instantiate the appropriate FAISS index for the config."""
        idx_type = self.config.index_type
        precision = self.config.vector_precision

        # If int8 precision is requested with Flat index, use ScalarQuantizer QT_8bit
        if precision == VectorPrecision.INT8 and idx_type in (
            IndexType.FLAT,
            IndexType.FLAT_IP,
        ):
            metric = (
                faiss.METRIC_INNER_PRODUCT
                if idx_type == IndexType.FLAT_IP
                else faiss.METRIC_L2
            )
            return faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, metric)

        if idx_type == IndexType.FLAT:
            return faiss.IndexFlatL2(dim)
        if idx_type == IndexType.FLAT_IP:
            return faiss.IndexFlatIP(dim)
        if idx_type == IndexType.HNSW:
            index = faiss.IndexHNSWFlat(dim, 32)
            index.hnsw.efConstruction = self.config.hnsw_ef_construction
            return index
        if idx_type in (IndexType.IVF_FLAT, IndexType.IVF_SQ8):
            # Ensure nlist never exceeds available training vectors
            nlist = max(1, min(256, int(math.sqrt(n_vectors))))
            if n_vectors < nlist:
                nlist = max(1, n_vectors)
            quantizer = faiss.IndexFlatL2(dim)
            if idx_type == IndexType.IVF_SQ8 or precision == VectorPrecision.INT8:
                return faiss.IndexIVFScalarQuantizer(
                    quantizer, dim, nlist, faiss.ScalarQuantizer.QT_8bit
                )
            return faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)

        raise ValueError(f"Unsupported index type: {idx_type}")

    def _configure_search_params(self, index: faiss.Index) -> None:
        """Apply runtime search hyperparameters (nprobe / efSearch)."""
        if hasattr(index, "nprobe"):
            index.nprobe = min(self.config.nprobe, getattr(index, "nlist", self.config.nprobe))
        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = self.config.hnsw_ef_search

    @staticmethod
    def save(
        index: faiss.Index,
        chunks: list[Chunk],
        directory: str | Path,
        name: str = "index",
    ) -> dict[str, Any]:
        """
        Persist the FAISS index and chunk metadata to *directory*.

        Returns a dict with ``index_path``, ``metadata_path``, and ``index_size_bytes``.
        """
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        index_path = out_dir / f"{name}.faiss"
        meta_path = out_dir / f"{name}_chunks.json"

        faiss.write_index(index, str(index_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in chunks], f)

        size_bytes = index_path.stat().st_size
        logger.info("Saved index (%d bytes) to %s", size_bytes, index_path)
        return {
            "index_path": index_path,
            "metadata_path": meta_path,
            "index_size_bytes": size_bytes,
        }

    @staticmethod
    def load(
        directory: str | Path,
        name: str = "index",
    ) -> tuple[faiss.Index, list[Chunk]]:
        """Load a saved FAISS index and its aligned chunk list."""
        in_dir = Path(directory)
        index_path = in_dir / f"{name}.faiss"
        meta_path = in_dir / f"{name}_chunks.json"

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Chunk metadata not found: {meta_path}")

        index = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        chunks = [Chunk(**item) for item in raw_chunks]
        return index, chunks

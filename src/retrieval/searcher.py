"""
Vector similarity search over a FAISS index.
"""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from src.chunking.chunker import Chunk


@dataclass
class SearchResult:
    """A single retrieved chunk with its similarity/distance score and rank."""

    chunk: Chunk
    score: float
    rank: int


class VectorSearcher:
    """
    Executes Top-K nearest-neighbour search against a FAISS index.

    Parameters
    ----------
    index : faiss.Index
        Populated FAISS index.
    chunks : list[Chunk]
        Chunks aligned with the index rows.
    """

    def __init__(self, index: faiss.Index, chunks: list[Chunk]) -> None:
        if index.ntotal != len(chunks):
            raise ValueError(
                f"Index size ({index.ntotal}) does not match chunk list ({len(chunks)})."
            )
        self.index = index
        self.chunks = chunks
        self._is_ip = getattr(index, "metric_type", faiss.METRIC_L2) == faiss.METRIC_INNER_PRODUCT

    def _raw_to_similarity(self, raw_score: float) -> float:
        """Convert FAISS distance/IP into a higher-is-better similarity score."""
        if self._is_ip:
            return float(raw_score)
        # L2 squared distance -> bounded similarity in (0, 1]
        return float(1.0 / (1.0 + max(0.0, raw_score)))

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """
        Search for the *top_k* most similar chunks to *query_vector* (shape ``(1, D)`` or ``(D,)``).
        """
        q = np.ascontiguousarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        k = min(top_k, self.index.ntotal)
        if k <= 0:
            return []

        distances, indices = self.index.search(q, k)
        results: list[SearchResult] = []
        for rank_idx, (dist, row_idx) in enumerate(zip(distances[0], indices[0]), start=1):
            if row_idx < 0 or row_idx >= len(self.chunks):
                continue
            results.append(
                SearchResult(
                    chunk=self.chunks[row_idx],
                    score=self._raw_to_similarity(float(dist)),
                    rank=rank_idx,
                )
            )
        return results

    def batch_search(
        self, query_vectors: np.ndarray, top_k: int = 5
    ) -> list[list[SearchResult]]:
        """Search for multiple queries at once (shape ``(Q, D)``)."""
        q = np.ascontiguousarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        k = min(top_k, self.index.ntotal)
        if k <= 0:
            return [[] for _ in range(len(q))]

        distances, indices = self.index.search(q, k)
        batch_results: list[list[SearchResult]] = []
        for row_dists, row_idxs in zip(distances, indices):
            hits: list[SearchResult] = []
            for rank_idx, (dist, row_idx) in enumerate(zip(row_dists, row_idxs), start=1):
                if row_idx < 0 or row_idx >= len(self.chunks):
                    continue
                hits.append(
                    SearchResult(
                        chunk=self.chunks[row_idx],
                        score=self._raw_to_similarity(float(dist)),
                        rank=rank_idx,
                    )
                )
            batch_results.append(hits)
        return batch_results

    @staticmethod
    def aggregate_to_doc_scores(results: list[SearchResult]) -> dict[str, float]:
        """
        Collapse chunk-level hits into ``{doc_id: max_score}`` preserving order.
        """
        doc_scores: dict[str, float] = {}
        for hit in results:
            did = hit.chunk.doc_id
            if did not in doc_scores or hit.score > doc_scores[did]:
                doc_scores[did] = hit.score
        return doc_scores

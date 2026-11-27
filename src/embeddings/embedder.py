"""
Unified embedding generation interface.

Wraps ``sentence-transformers`` with:
- Automatic GPU/CPU selection (``device="auto"``)
- Model-specific query and passage prefixes (BGE, E5, MiniLM)
- Optional L2 normalisation
- Optional PCA dimensionality reduction for Experiment D
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from src.chunking.chunker import Chunk
from src.config import EmbeddingConfig
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def resolve_device(device: str = "auto") -> str:
    """Resolve ``'auto'`` to ``'cuda'`` when available, otherwise ``'cpu'``."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Embedder:
    """
    Generates dense vector embeddings for chunks and queries.

    Parameters
    ----------
    config : EmbeddingConfig, optional
        Model name, batch size, normalisation, device, and optional PCA dimension.
    """

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self.device = resolve_device(self.config.device)
        self._model = None
        self._pca: Optional[PCA] = None

    def _load_model(self):
        """Lazily load the SentenceTransformer model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model_id = self.config.model_name.value
            logger.info("Loading embedding model %s on %s", model_id, self.device)
            self._model = SentenceTransformer(model_id, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        """Effective output dimension (native or PCA-reduced)."""
        return self.config.effective_dimension

    def embed_texts(
        self,
        texts: list[str],
        is_query: bool = False,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Embed raw strings into a ``float32`` numpy array of shape ``(N, D)``.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        model = self._load_model()
        prefix = self.config.query_prefix if is_query else self.config.passage_prefix
        prefixed = [f"{prefix}{t}" for t in texts] if prefix else texts

        vectors = model.encode(
            prefixed,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        target_dim = self.config.dimension
        if target_dim is not None and target_dim < vectors.shape[1]:
            vectors = self._apply_pca(vectors, target_dim, fit=not is_query)
            if self.config.normalize:
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                vectors = vectors / norms

        return vectors.astype(np.float32)

    def _apply_pca(self, vectors: np.ndarray, target_dim: int, fit: bool) -> np.ndarray:
        """Fit or transform embeddings with PCA to *target_dim*."""
        if fit or self._pca is None:
            if len(vectors) < target_dim:
                raise ValueError(
                    f"Cannot fit PCA to {target_dim} dims with only {len(vectors)} samples."
                )
            self._pca = PCA(n_components=target_dim, random_state=42)
            return self._pca.fit_transform(vectors)
        return self._pca.transform(vectors)

    def embed_chunks(
        self, chunks: list[Chunk], show_progress: bool = False
    ) -> np.ndarray:
        """Embed a list of :class:`Chunk` objects using passage prefixes."""
        texts = [c.text for c in chunks]
        return self.embed_texts(texts, is_query=False, show_progress=show_progress)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into shape ``(1, D)``."""
        return self.embed_texts([query], is_query=True, show_progress=False)

    def embed_queries(
        self, queries: list[str], show_progress: bool = False
    ) -> np.ndarray:
        """Embed multiple query strings into shape ``(Q, D)``."""
        return self.embed_texts(queries, is_query=True, show_progress=show_progress)

"""
Token-based document chunking engine.

Uses ``tiktoken`` so chunk sizes and overlaps are measured in exact
tokens rather than character approximations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import tiktoken

from src.config import ChunkingConfig
from src.ingestion.loader import Document
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A single token-bounded chunk derived from a Document."""

    chunk_id: str
    doc_id: str
    text: str
    token_count: int
    chunk_index: int
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class TokenChunker:
    """
    Splits documents into overlapping fixed-token-length chunks.

    Parameters
    ----------
    config : ChunkingConfig, optional
        Chunk size, overlap, and tiktoken encoding name.
    """

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()
        self.encoding = tiktoken.get_encoding(self.config.tokenizer)

    def count_tokens(self, text: str) -> int:
        """Return exact token count for *text*."""
        if not text:
            return 0
        return len(self.encoding.encode(text, disallowed_special=()))

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """
        Split a single :class:`Document` into one or more :class:`Chunk` objects.
        """
        full_text = doc.full_text
        if not full_text:
            return []

        tokens = self.encoding.encode(full_text, disallowed_special=())
        total_tokens = len(tokens)
        if total_tokens == 0:
            return []

        size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        step = size - overlap

        chunks: list[Chunk] = []
        start = 0
        idx = 0

        while start < total_tokens:
            end = min(start + size, total_tokens)
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens).strip()

            if chunk_text:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}__chunk_{idx}",
                        doc_id=doc.doc_id,
                        text=chunk_text,
                        token_count=len(chunk_tokens),
                        chunk_index=idx,
                        title=doc.title,
                        metadata=dict(doc.metadata),
                    )
                )
                idx += 1

            if end >= total_tokens:
                break
            start += step

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk a list of documents, returning a flat list of chunks."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))

        logger.info(
            "Chunked %d documents into %d chunks (size=%d, overlap=%d)",
            len(documents),
            len(all_chunks),
            self.config.chunk_size,
            self.config.chunk_overlap,
        )
        return all_chunks

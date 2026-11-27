"""Tests for token-based chunking."""

from __future__ import annotations

from src.chunking.chunker import TokenChunker
from src.config import ChunkingConfig
from src.ingestion.loader import Document


class TestTokenChunker:
    def test_empty_document_returns_no_chunks(self):
        chunker = TokenChunker(ChunkingConfig(chunk_size=64, chunk_overlap=16))
        doc = Document(doc_id="empty", title="", text="")
        assert chunker.chunk_document(doc) == []

    def test_short_document_single_chunk(self):
        chunker = TokenChunker(ChunkingConfig(chunk_size=128, chunk_overlap=25))
        doc = Document(doc_id="short", title="Short", text="Just a few words here.")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "short__chunk_0"
        assert chunks[0].doc_id == "short"
        assert chunks[0].token_count <= 128

    def test_long_document_multiple_overlapping_chunks(self):
        chunker = TokenChunker(ChunkingConfig(chunk_size=64, chunk_overlap=16))
        long_text = " ".join(["retrieval"] * 200)
        doc = Document(doc_id="long", title="", text=long_text)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 2
        for i, c in enumerate(chunks):
            assert c.chunk_index == i
            assert c.token_count <= 64
        # Check overlap: end of chunk 0 and start of chunk 1 share tokens
        assert chunks[0].text[:20] == chunks[1].text[:20]

    def test_chunk_documents_batch(self, sample_documents):
        docs = [Document(doc_id=d["_id"], title=d["title"], text=d["text"]) for d in sample_documents]
        chunker = TokenChunker(ChunkingConfig(chunk_size=64, chunk_overlap=10))
        chunks = chunker.chunk_documents(docs)
        assert len(chunks) >= 3

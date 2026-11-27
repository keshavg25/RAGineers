"""End-to-end tests for the RAG pipeline using deterministic mock embedder & LLM."""

from __future__ import annotations

import zlib

import numpy as np

from src.config import ChunkingConfig, ExperimentConfig, RetrievalConfig
from src.ingestion.loader import Document
from src.rag.llm_client import LLMResponse
from src.rag.pipeline import RAGPipeline


class _MockEmbedder:
    """Fast deterministic bag-of-hash embedder for unit tests."""

    dimension = 128

    def embed_chunks(self, chunks, show_progress: bool = False) -> np.ndarray:
        return self._encode([c.text for c in chunks])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode([query])

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().strip("?.,!").split():
                idx = zlib.crc32(tok.strip("?.,!").encode("utf-8")) % self.dimension
                vecs[i, idx] += 1.0
            norm = np.linalg.norm(vecs[i])
            if norm > 0:
                vecs[i] /= norm
        return vecs


class _MockLLMClient:
    """Deterministic mock LLM client."""

    def generate(self, messages, temperature=None, max_tokens=None) -> LLMResponse:
        user_msg = messages[-1]["content"]
        return LLMResponse(
            text=f"Mock answer based on {len(user_msg)} chars of context.",
            model="mock-llm",
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
        )


class TestRAGPipeline:
    def test_ingest_retrieve_and_query(self, sample_documents):
        docs = [Document(doc_id=d["_id"], title=d["title"], text=d["text"]) for d in sample_documents]
        cfg = ExperimentConfig(
            experiment_id="PIPE_TEST",
            experiment_name="pipeline_test",
            chunking=ChunkingConfig(chunk_size=128, chunk_overlap=20),
            retrieval=RetrievalConfig(top_k=2),
        )
        pipeline = RAGPipeline(config=cfg, llm_client=_MockLLMClient())
        pipeline.embedder = _MockEmbedder()  # swap in fast deterministic embedder

        stats = pipeline.ingest(docs)
        assert stats["num_documents"] == 3
        assert stats["num_chunks"] >= 3

        ans = pipeline.query("What are the types of machine learning?")
        assert "Mock answer" in ans.answer
        assert len(ans.retrieved_chunks) == 2
        assert ans.retrieved_chunks[0].chunk.doc_id == "doc1"
        assert ans.context_token_count > 0
        assert ans.total_latency_ms >= ans.retrieval_latency_ms

    def test_retrieve_only_mode(self, sample_documents):
        docs = [Document(doc_id=d["_id"], title=d["title"], text=d["text"]) for d in sample_documents]
        pipeline = RAGPipeline(llm_client=_MockLLMClient())
        pipeline.embedder = _MockEmbedder()
        pipeline.ingest(docs)

        ans = pipeline.query("How do neural networks work?", generate_answer=False)
        assert ans.answer == ""
        assert ans.generation_latency_ms == 0.0
        assert len(ans.retrieved_chunks) > 0

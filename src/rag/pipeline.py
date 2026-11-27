"""
End-to-end Retrieval-Augmented Generation (RAG) pipeline.

Ties together document preprocessing, token-based chunking, dense
embedding, FAISS indexing, similarity search, and LLM answer generation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from src.chunking.chunker import Chunk, TokenChunker
from src.config import ExperimentConfig
from src.embeddings.embedder import Embedder
from src.ingestion.loader import Document
from src.preprocessing.preprocessor import preprocess_documents
from src.rag.llm_client import LLMClient, LLMResponse
from src.rag.prompt import build_rag_messages
from src.retrieval.index_builder import VectorIndexBuilder
from src.retrieval.searcher import SearchResult, VectorSearcher
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RAGAnswer:
    """Complete output of a single RAG query."""

    question: str
    answer: str
    retrieved_chunks: list[SearchResult]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    context_token_count: int
    llm_model: str = ""
    metadata: dict = field(default_factory=dict)


class RAGPipeline:
    """
    Configurable end-to-end RAG pipeline.

    Parameters
    ----------
    config : ExperimentConfig, optional
        Pipeline configuration (chunking, embedding, retrieval, LLM).
    llm_client : LLMClient, optional
        Optional pre-configured or mock LLM client.
    """

    def __init__(
        self,
        config: ExperimentConfig | None = None,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.config = config or ExperimentConfig(
            experiment_id="interactive",
            experiment_name="interactive",
        )
        self.chunker = TokenChunker(self.config.chunking)
        self.embedder = Embedder(self.config.embedding)
        self.index_builder = VectorIndexBuilder(self.config.retrieval)
        self.llm_client = llm_client or LLMClient(self.config.llm)

        self.chunks: list[Chunk] = []
        self.searcher: Optional[VectorSearcher] = None
        self.embedding_time_s: float = 0.0
        self.index_build_time_s: float = 0.0

    def ingest(self, documents: list[Document], show_progress: bool = False) -> dict[str, float]:
        """
        Preprocess, chunk, embed, and index *documents*.

        Returns timing and count statistics.
        """
        cleaned = preprocess_documents(documents)
        self.chunks = self.chunker.chunk_documents(cleaned)
        if not self.chunks:
            raise ValueError("No non-empty chunks produced from the provided documents.")

        t0 = time.perf_counter()
        vectors = self.embedder.embed_chunks(self.chunks, show_progress=show_progress)
        self.embedding_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        index = self.index_builder.build(vectors, self.chunks)
        self.index_build_time_s = time.perf_counter() - t1

        self.searcher = VectorSearcher(index, self.chunks)
        return {
            "num_documents": len(cleaned),
            "num_chunks": len(self.chunks),
            "embedding_time_s": self.embedding_time_s,
            "index_build_time_s": self.index_build_time_s,
        }

    def retrieve(self, question: str, top_k: Optional[int] = None) -> tuple[list[SearchResult], float]:
        """
        Retrieve top-k chunks for *question*. Returns ``(results, latency_ms)``.
        """
        if self.searcher is None:
            raise RuntimeError("Pipeline has not been indexed yet. Call ingest() first.")

        k = top_k or self.config.retrieval.top_k
        t0 = time.perf_counter()
        q_vec = self.embedder.embed_query(question)
        results = self.searcher.search(q_vec, top_k=k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        generate_answer: bool = True,
    ) -> RAGAnswer:
        """
        Execute retrieval and (optionally) LLM answer generation for *question*.
        """
        results, retrieval_ms = self.retrieve(question, top_k=top_k)
        context_tokens = sum(r.chunk.token_count for r in results)

        if not generate_answer:
            return RAGAnswer(
                question=question,
                answer="",
                retrieved_chunks=results,
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=0.0,
                total_latency_ms=retrieval_ms,
                context_token_count=context_tokens,
            )

        messages = build_rag_messages(question, results)
        t0 = time.perf_counter()
        llm_resp: LLMResponse = self.llm_client.generate(messages)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        return RAGAnswer(
            question=question,
            answer=llm_resp.text,
            retrieved_chunks=results,
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=gen_ms,
            total_latency_ms=retrieval_ms + gen_ms,
            context_token_count=context_tokens,
            llm_model=llm_resp.model,
            metadata={
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
            },
        )

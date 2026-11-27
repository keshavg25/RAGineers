"""
FastAPI backend for the RAG Quality-Latency-Memory Frontier platform.

Run with:
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.analysis.pareto import get_pareto_frontier_2d
from src.config import (
    ChunkingConfig,
    EmbeddingConfig,
    EmbeddingModelName,
    ExperimentConfig,
    IndexType,
    LLMConfig,
    RetrievalConfig,
    SystemConfig,
    VectorPrecision,
)
from src.experiments.config_generator import generate_experiment_configs
from src.experiments.result_store import ResultStore
from src.ingestion.loader import Document
from src.rag.pipeline import RAGPipeline
from src.utils.hardware import get_hardware_info

app = FastAPI(
    title="RAG Quality-Latency-Memory Frontier API",
    version="1.0.0",
    description="Backend API for interactive RAG playground, experiment results, and Pareto analysis.",
)

_sys_cfg = SystemConfig()
_active_pipeline: Optional[RAGPipeline] = None


# ── Request / Response Models ─────────────────────────────────────────────

class IngestDocumentItem(BaseModel):
    doc_id: str
    title: str = ""
    text: str


class IngestRequest(BaseModel):
    documents: list[IngestDocumentItem]
    chunk_size: int = Field(256, ge=64, le=4096)
    chunk_overlap: int = Field(50, ge=0)
    embedding_model: EmbeddingModelName = EmbeddingModelName.BGE_BASE
    index_type: IndexType = IndexType.FLAT
    vector_precision: VectorPrecision = VectorPrecision.FLOAT32


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)
    generate_answer: bool = True


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service status, hardware summary, and stored experiment counts."""
    store = ResultStore(_sys_cfg.db_full_path)
    hw = get_hardware_info()
    return {
        "status": "ok",
        "experiments_summary": store.summary(),
        "gpu_available": hw.get("gpu", {}).get("cuda_available", False),
        "ram_gb": hw.get("memory", {}).get("total_gb"),
    }


@app.get("/experiments/configs")
def list_experiment_configs(
    group: Optional[str] = None,
    include_stretch: bool = True,
) -> list[dict[str, Any]]:
    """Return all configured experiment definitions from YAML."""
    groups = [group] if group else None
    configs = generate_experiment_configs(
        baseline_path=_sys_cfg.resolve_path("configs/baseline.yaml"),
        experiments_path=_sys_cfg.resolve_path("configs/experiments.yaml"),
        include_stretch=include_stretch,
        groups=groups,
    )
    return [c.model_dump(mode="json") for c in configs]


@app.get("/experiments/results")
def list_experiment_results(
    group: Optional[str] = None,
    status: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return persisted experiment results from SQLite."""
    store = ResultStore(_sys_cfg.db_full_path)
    df = store.load_by_group(group) if group else store.load_all()
    if status and not df.empty:
        df = df[df["status"] == status]
    if df.empty:
        return []
    return df.where(df.notna(), None).to_dict(orient="records")


@app.get("/experiments/pareto")
def get_pareto_configs(
    x_col: str = "retrieval_latency_median_ms",
    y_col: str = "ndcg_at_k",
) -> list[dict[str, Any]]:
    """Return Pareto-optimal configurations for two metrics."""
    store = ResultStore(_sys_cfg.db_full_path)
    df = store.load_completed()
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return []
    frontier = get_pareto_frontier_2d(df, cost_col=x_col, quality_col=y_col)
    return frontier.where(frontier.notna(), None).to_dict(orient="records")


@app.post("/rag/ingest")
def ingest_documents(req: IngestRequest) -> dict[str, Any]:
    """Build an in-memory RAG pipeline for interactive playground queries."""
    global _active_pipeline
    if not req.documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    cfg = ExperimentConfig(
        experiment_id="api_interactive",
        experiment_name="api_interactive",
        chunking=ChunkingConfig(chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap),
        embedding=EmbeddingConfig(model_name=req.embedding_model),
        retrieval=RetrievalConfig(
            index_type=req.index_type,
            vector_precision=req.vector_precision,
        ),
        llm=LLMConfig(
            base_url=_sys_cfg.ollama_base_url,
            model=_sys_cfg.ollama_model,
        ),
    )
    docs = [Document(doc_id=d.doc_id, title=d.title, text=d.text) for d in req.documents]
    pipeline = RAGPipeline(config=cfg)
    stats = pipeline.ingest(docs)
    _active_pipeline = pipeline
    return {"status": "indexed", **stats}


@app.post("/rag/query")
def query_rag(req: QueryRequest) -> dict[str, Any]:
    """Query the currently indexed RAG pipeline."""
    if _active_pipeline is None:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Call /rag/ingest first.")

    ans = _active_pipeline.query(
        req.question, top_k=req.top_k, generate_answer=req.generate_answer
    )
    return {
        "question": ans.question,
        "answer": ans.answer,
        "retrieval_latency_ms": ans.retrieval_latency_ms,
        "generation_latency_ms": ans.generation_latency_ms,
        "total_latency_ms": ans.total_latency_ms,
        "context_token_count": ans.context_token_count,
        "retrieved_chunks": [
            {
                "rank": r.rank,
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "score": r.score,
                "token_count": r.chunk.token_count,
                "text": r.chunk.text,
            }
            for r in ans.retrieved_chunks
        ],
    }

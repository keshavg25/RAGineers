"""
Single-experiment execution engine.

Runs one :class:`~src.config.ExperimentConfig` end-to-end:
1. Sets deterministic seeds & records hardware info.
2. Preprocesses & chunks the corpus (applying ``corpus_multiplier`` for Exp F).
3. Embeds chunks, builds FAISS index, measures index size on disk.
4. Benchmarks retrieval latency (warm-up + repeated runs) and throughput (QPS).
5. Computes Recall@K, Precision@K, MRR, nDCG@K against ``qrels``.
6. Optionally evaluates answer quality via LLM + :class:`LLMJudge`.
7. Returns a structured result dictionary ready for :class:`ResultStore`.
"""

from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.benchmarking.latency import compute_latency_stats
from src.benchmarking.memory import MemoryTracker
from src.benchmarking.throughput import measure_throughput
from src.config import ExperimentConfig
from src.evaluation.answer_metrics import AnswerEvaluation, LLMJudge
from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.ingestion.loader import Document, Query
from src.rag.llm_client import LLMClient
from src.rag.pipeline import RAGPipeline
from src.rag.prompt import format_context
from src.retrieval.index_builder import VectorIndexBuilder
from src.retrieval.searcher import VectorSearcher
from src.utils.hardware import get_hardware_info
from src.utils.logging_config import get_logger
from src.utils.seeds import set_global_seeds

logger = get_logger(__name__)


def _scale_corpus(documents: list[Document], multiplier: int) -> list[Document]:
    """Replicate corpus documents for scalability experiments (Experiment F)."""
    if multiplier <= 1:
        return documents
    scaled: list[Document] = list(documents)
    for copy_idx in range(1, multiplier):
        for doc in documents:
            scaled.append(
                Document(
                    doc_id=f"{doc.doc_id}__dup{copy_idx}",
                    title=doc.title,
                    text=doc.text,
                    metadata=dict(doc.metadata),
                )
            )
    return scaled


class ExperimentRunner:
    """
    Executes a single controlled RAG experiment and captures all metrics.
    """

    def __init__(
        self,
        index_dir: str | Path = "indexes",
        evaluate_answers: bool = False,
        answer_eval_limit: int = 50,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.evaluate_answers = evaluate_answers
        self.answer_eval_limit = answer_eval_limit
        self.llm_client = llm_client

    def run(
        self,
        config: ExperimentConfig,
        documents: list[Document],
        queries: list[Query],
        qrels: dict[str, dict[str, int]],
        dataset_id: str = "scifact",
    ) -> dict[str, Any]:
        """
        Execute *config* and return a flat result dict matching :class:`ResultStore`.
        Never raises on runtime/OOM errors; instead records ``status='failed'``.
        """
        started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        set_global_seeds(config.random_seed)
        hw_info = get_hardware_info()

        eval_queries = queries[: config.num_queries] if config.num_queries else queries
        scaled_docs = _scale_corpus(documents, config.corpus_multiplier)

        base_record: dict[str, Any] = {
            "experiment_id": config.experiment_id,
            "experiment_name": config.experiment_name,
            "experiment_group": config.experiment_group,
            "description": config.description,
            "dataset_id": dataset_id,
            "chunk_size": config.chunking.chunk_size,
            "chunk_overlap": config.chunking.chunk_overlap,
            "embedding_model": config.embedding.model_name.value,
            "embedding_dimension": config.embedding.effective_dimension,
            "vector_precision": config.retrieval.vector_precision.value,
            "index_type": config.retrieval.index_type.value,
            "top_k": config.retrieval.top_k,
            "llm_model": config.llm.model,
            "random_seed": config.random_seed,
            "num_documents": len(scaled_docs),
            "num_queries": len(eval_queries),
            "full_config_json": config.model_dump(mode="json"),
            "hardware_info_json": hw_info,
            "started_at": started_at,
        }

        try:
            pipeline = RAGPipeline(config=config, llm_client=self.llm_client)

            with MemoryTracker() as mem_tracker:
                ingest_stats = pipeline.ingest(scaled_docs, show_progress=True)

            # Save index temporarily or to index_dir to measure exact byte size
            self.index_dir.mkdir(parents=True, exist_ok=True)
            idx_meta = VectorIndexBuilder.save(
                pipeline.searcher.index,
                pipeline.chunks,
                self.index_dir,
                name=config.experiment_id,
            )

            # Warm-up retrieval
            for w in range(config.warmup_runs):
                if eval_queries:
                    pipeline.retrieve(eval_queries[w % len(eval_queries)].text)

            # Measure retrieval latency & collect retrieved doc scores
            retrieved_by_query: dict[str, dict[str, float]] = {}
            retrieval_latencies_ms: list[float] = []

            for q in eval_queries:
                run_latencies: list[float] = []
                hits = []
                for _ in range(max(1, config.num_runs)):
                    hits, lat_ms = pipeline.retrieve(q.text)
                    run_latencies.append(lat_ms)
                retrieval_latencies_ms.append(
                    compute_latency_stats(run_latencies).median_ms
                )
                retrieved_by_query[q.query_id] = VectorSearcher.aggregate_to_doc_scores(hits)

            ret_lat_stats = compute_latency_stats(retrieval_latencies_ms)

            # Throughput measurement (1 pass over queries)
            tp_stats = measure_throughput(
                lambda q: pipeline.retrieve(q.text),
                eval_queries,
            )

            # Filter qrels to evaluated queries
            eval_qids = {q.query_id for q in eval_queries}
            eval_qrels = {qid: rels for qid, rels in qrels.items() if qid in eval_qids}
            ir_report = evaluate_retrieval(
                retrieved_by_query, eval_qrels, k=config.retrieval.top_k
            )

            # Optional Answer Quality evaluation
            e2e_latencies_ms: list[float] = []
            ans_scores = {
                "faithfulness_score": None,
                "correctness_score": None,
                "relevance_score": None,
            }
            num_errors = 0

            if self.evaluate_answers and eval_queries:
                judge = LLMJudge(pipeline.llm_client)
                evals: list[AnswerEvaluation] = []
                for q in eval_queries[: self.answer_eval_limit]:
                    try:
                        rag_ans = pipeline.query(q.text, generate_answer=True)
                        e2e_latencies_ms.append(rag_ans.total_latency_ms)
                        ctx = format_context(rag_ans.retrieved_chunks)
                        ev = judge.evaluate(q.text, ctx, rag_ans.answer)
                        evals.append(ev)
                    except Exception as exc:
                        logger.warning("Answer eval failed for %s: %s", q.query_id, exc)
                        num_errors += 1

                if evals:
                    agg = LLMJudge.aggregate(evals)
                    ans_scores["faithfulness_score"] = agg["faithfulness_score"]
                    ans_scores["correctness_score"] = agg["correctness_score"]
                    ans_scores["relevance_score"] = agg["context_relevance_score"]

            e2e_stats = compute_latency_stats(e2e_latencies_ms)
            snap = mem_tracker.snapshot

            completed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            base_record.update(
                {
                    "num_chunks": int(ingest_stats["num_chunks"]),
                    "embedding_time_s": float(ingest_stats["embedding_time_s"]),
                    "index_build_time_s": float(ingest_stats["index_build_time_s"]),
                    "recall_at_k": ir_report.recall_at_k,
                    "precision_at_k": ir_report.precision_at_k,
                    "mrr": ir_report.mrr,
                    "ndcg_at_k": ir_report.ndcg_at_k,
                    "retrieval_latency_median_ms": ret_lat_stats.median_ms,
                    "retrieval_latency_p50_ms": ret_lat_stats.p50_ms,
                    "retrieval_latency_p95_ms": ret_lat_stats.p95_ms,
                    "e2e_latency_median_ms": e2e_stats.median_ms if e2e_latencies_ms else None,
                    "e2e_latency_p50_ms": e2e_stats.p50_ms if e2e_latencies_ms else None,
                    "e2e_latency_p95_ms": e2e_stats.p95_ms if e2e_latencies_ms else None,
                    "faithfulness_score": ans_scores["faithfulness_score"],
                    "correctness_score": ans_scores["correctness_score"],
                    "relevance_score": ans_scores["relevance_score"],
                    "memory_peak_mb": snap.tracemalloc_peak_mb if snap else 0.0,
                    "gpu_memory_peak_mb": snap.gpu_peak_mb if snap else None,
                    "index_size_bytes": int(idx_meta["index_size_bytes"]),
                    "throughput_qps": tp_stats.qps,
                    "cpu_utilization_pct": tp_stats.cpu_utilization_pct,
                    "status": "completed",
                    "error_message": "",
                    "num_errors": num_errors,
                    "completed_at": completed_at,
                }
            )
            return base_record

        except Exception as exc:
            logger.exception("Experiment %s failed: %s", config.experiment_id, exc)
            base_record.update(
                {
                    "status": "failed",
                    "error_message": str(exc),
                    "num_errors": 1,
                    "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            return base_record

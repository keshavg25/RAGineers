"""
Information Retrieval (IR) evaluation metrics.

Implements mathematically verified:
- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)

All functions operate on ranked lists of document IDs and BEIR-style
``qrels`` dictionaries ``{query_id: {doc_id: relevance_score}}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant: Mapping[str, int],
    k: int,
) -> float:
    """
    Fraction of relevant documents appearing in the top-*k* retrieved results.
    Returns 0.0 if there are no relevant documents.
    """
    if k <= 0 or not relevant:
        return 0.0
    rel_set = {doc_id for doc_id, score in relevant.items() if score > 0}
    if not rel_set:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in rel_set)
    return hits / len(rel_set)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant: Mapping[str, int],
    k: int,
) -> float:
    """
    Fraction of the top-*k* retrieved slots that are relevant.
    Denominator is *k* (standard IR definition).
    """
    if k <= 0:
        return 0.0
    rel_set = {doc_id for doc_id, score in relevant.items() if score > 0}
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in rel_set)
    return hits / k


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant: Mapping[str, int],
    k: int | None = None,
) -> float:
    """
    1 / rank (1-indexed) of the first relevant document, or 0.0 if none found.
    """
    rel_set = {doc_id for doc_id, score in relevant.items() if score > 0}
    if not rel_set:
        return 0.0
    candidates = retrieved_ids[:k] if k is not None else retrieved_ids
    for rank, doc_id in enumerate(candidates, start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant: Mapping[str, int],
    k: int,
) -> float:
    """
    Normalized Discounted Cumulative Gain at *k* using exponential gain
    ``(2^rel - 1) / log2(rank + 1)``.
    """
    if k <= 0 or not relevant:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        rel = max(0, relevant.get(doc_id, 0))
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted((max(0, r) for r in relevant.values() if r > 0), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


@dataclass
class RetrievalMetricsReport:
    """Aggregated retrieval evaluation metrics across a query set."""

    k: int
    num_queries: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    recall_ci95: float = 0.0
    ndcg_ci95: float = 0.0
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)


def _ci95(values: list[float]) -> float:
    """Compute 95% confidence interval half-width (1.96 * std / sqrt(n))."""
    if len(values) < 2:
        return 0.0
    return float(1.96 * np.std(values, ddof=1) / math.sqrt(len(values)))


def evaluate_retrieval(
    retrieved_by_query: Mapping[str, Mapping[str, float] | Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> RetrievalMetricsReport:
    """
    Evaluate retrieval results against ground-truth *qrels* at cutoff *k*.

    Parameters
    ----------
    retrieved_by_query : mapping
        ``{query_id: {doc_id: score}}`` (sorted or unsorted) OR
        ``{query_id: [doc_id, ...]}`` (already ranked).
    qrels : mapping
        ``{query_id: {doc_id: relevance_score}}``.
    k : int
        Cutoff rank.
    """
    recalls: list[float] = []
    precisions: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    per_query: dict[str, dict[str, float]] = {}

    for qid, rels in qrels.items():
        if not any(score > 0 for score in rels.values()):
            continue

        raw = retrieved_by_query.get(qid, [])
        if isinstance(raw, Mapping):
            ranked_ids = [
                doc_id
                for doc_id, _ in sorted(raw.items(), key=lambda x: x[1], reverse=True)
            ]
        else:
            ranked_ids = list(raw)

        r = recall_at_k(ranked_ids, rels, k)
        p = precision_at_k(ranked_ids, rels, k)
        rr = reciprocal_rank(ranked_ids, rels, k=None)
        n = ndcg_at_k(ranked_ids, rels, k)

        recalls.append(r)
        precisions.append(p)
        rrs.append(rr)
        ndcgs.append(n)
        per_query[qid] = {
            f"recall@{k}": r,
            f"precision@{k}": p,
            "mrr": rr,
            f"ndcg@{k}": n,
        }

    n_eval = len(recalls)
    if n_eval == 0:
        return RetrievalMetricsReport(
            k=k,
            num_queries=0,
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr=0.0,
            ndcg_at_k=0.0,
        )

    return RetrievalMetricsReport(
        k=k,
        num_queries=n_eval,
        recall_at_k=float(np.mean(recalls)),
        precision_at_k=float(np.mean(precisions)),
        mrr=float(np.mean(rrs)),
        ndcg_at_k=float(np.mean(ndcgs)),
        recall_ci95=_ci95(recalls),
        ndcg_ci95=_ci95(ndcgs),
        per_query=per_query,
    )

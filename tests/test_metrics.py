"""Tests for retrieval metrics and LLM-as-Judge answer evaluation."""

from __future__ import annotations

import math

import pytest

from src.evaluation.answer_metrics import LLMJudge, _parse_judge_json
from src.evaluation.retrieval_metrics import (
    evaluate_retrieval,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.rag.llm_client import LLMResponse


class TestRetrievalMetrics:
    def test_recall_precision_mrr_ndcg_exact_values(self):
        # 2 relevant docs: d1 (rel=1), d3 (rel=1)
        rel = {"d1": 1, "d3": 1}
        retrieved = ["d2", "d1", "d4", "d3"]

        # At K=2: d1 found -> Recall = 1/2 = 0.5, Precision = 1/2 = 0.5
        assert recall_at_k(retrieved, rel, k=2) == pytest.approx(0.5)
        assert precision_at_k(retrieved, rel, k=2) == pytest.approx(0.5)
        # First relevant is d1 at rank 2 -> RR = 0.5
        assert reciprocal_rank(retrieved, rel) == pytest.approx(0.5)

        # nDCG@2: dcg = 1/log2(3), idcg = 1/log2(2) + 1/log2(3)
        expected_ndcg = (1.0 / math.log2(3)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
        assert ndcg_at_k(retrieved, rel, k=2) == pytest.approx(expected_ndcg)

    def test_edge_cases_empty_and_zero_k(self):
        assert recall_at_k(["d1"], {"d1": 1}, k=0) == 0.0
        assert recall_at_k([], {"d1": 1}, k=5) == 0.0
        assert recall_at_k(["d1"], {}, k=5) == 0.0
        assert precision_at_k(["d1"], {"d1": 1}, k=0) == 0.0
        assert reciprocal_rank(["d2"], {"d1": 1}) == 0.0
        assert ndcg_at_k(["d2"], {"d1": 1}, k=5) == 0.0

    def test_evaluate_retrieval_with_score_dicts(self, sample_retrieved, sample_qrels):
        report = evaluate_retrieval(sample_retrieved, sample_qrels, k=1)
        assert report.num_queries == 3
        assert report.recall_at_k == pytest.approx(1.0)
        assert report.precision_at_k == pytest.approx(1.0)
        assert report.mrr == pytest.approx(1.0)
        assert report.ndcg_at_k == pytest.approx(1.0)


class _MockJudgeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, messages, temperature=None, max_tokens=None) -> LLMResponse:
        return LLMResponse(text=self.reply, model="mock-judge")


class TestAnswerMetrics:
    def test_parse_judge_json_with_fences_and_clamping(self):
        raw = '```json\n{"faithfulness": 5, "correctness": 6, "context_relevance": 0, "completeness": 4, "reason": "good"}\n```'
        ev = _parse_judge_json(raw)
        assert ev.faithfulness == 5.0
        assert ev.correctness == 5.0  # clamped from 6
        assert ev.context_relevance == 1.0  # clamped from 0
        assert ev.completeness == 4.0
        assert ev.reason == "good"

    def test_llm_judge_evaluate_and_aggregate(self):
        llm = _MockJudgeLLM(
            '{"faithfulness": 4, "correctness": 5, "context_relevance": 4, "completeness": 3, "reason": "solid"}'
        )
        judge = LLMJudge(llm)
        ev1 = judge.evaluate("Q?", "Ctx", "Ans")
        ev2 = judge.evaluate("Q2?", "Ctx2", "Ans2")
        agg = LLMJudge.aggregate([ev1, ev2])
        assert agg["faithfulness_score"] == pytest.approx(4.0)
        assert agg["correctness_score"] == pytest.approx(5.0)
        assert agg["completeness_score"] == pytest.approx(3.0)

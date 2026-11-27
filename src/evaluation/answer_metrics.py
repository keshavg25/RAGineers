"""
Answer quality evaluation using LLM-as-a-Judge.

Evaluates:
- Faithfulness (1-5): Is the answer grounded in the retrieved context?
- Correctness (1-5): Does the answer accurately address the question?
- Context Relevance (1-5): Are the retrieved passages relevant to the question?
- Answer Completeness (1-5): Does the answer cover the key points?

Limitations (documented for academic rigor):
LLM-as-Judge scores are indicative proxies rather than ground truth. They
can exhibit verbosity bias, position bias, and sensitivity to judge model
capability, and should be cross-checked with human evaluation on a subset.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.rag.llm_client import LLMClient
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial scientific evaluation judge. "
    "Score the RAG system's output strictly on a 1 to 5 integer scale for each criterion. "
    "Respond ONLY with valid JSON containing keys: "
    '"faithfulness", "correctness", "context_relevance", "completeness", "reason".'
)


@dataclass
class AnswerEvaluation:
    """Evaluation scores for a single generated answer."""

    faithfulness: float
    correctness: float
    context_relevance: float
    completeness: float
    reason: str = ""


def _parse_judge_json(raw_text: str) -> AnswerEvaluation:
    """Parse JSON from LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    data = json.loads(cleaned)

    def _clamp(val: object) -> float:
        num = float(val)
        return max(1.0, min(5.0, num))

    return AnswerEvaluation(
        faithfulness=_clamp(data.get("faithfulness", 1)),
        correctness=_clamp(data.get("correctness", 1)),
        context_relevance=_clamp(data.get("context_relevance", 1)),
        completeness=_clamp(data.get("completeness", 1)),
        reason=str(data.get("reason", "")),
    )


class LLMJudge:
    """
    Uses an :class:`LLMClient` to score RAG answers against retrieved context.
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def evaluate(
        self,
        question: str,
        context: str,
        answer: str,
        reference_docs: Optional[str] = None,
    ) -> AnswerEvaluation:
        """Score a single ``(question, context, answer)`` tuple."""
        ref_block = f"\nReference Information:\n{reference_docs}\n" if reference_docs else ""
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Context:\n{context}\n"
            f"{ref_block}\n"
            f"Generated Answer:\n{answer}\n\n"
            "Score each criterion from 1 (worst) to 5 (best) and return JSON:\n"
            '{"faithfulness": <1-5>, "correctness": <1-5>, '
            '"context_relevance": <1-5>, "completeness": <1-5>, "reason": "<brief>"}'
        )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        response = self.llm_client.generate(messages, temperature=0.0, max_tokens=256)
        try:
            return _parse_judge_json(response.text)
        except Exception as exc:
            logger.warning("Failed to parse LLMJudge output (%s): %s", exc, response.text[:200])
            return AnswerEvaluation(
                faithfulness=1.0,
                correctness=1.0,
                context_relevance=1.0,
                completeness=1.0,
                reason=f"parse_error: {exc}",
            )

    @staticmethod
    def aggregate(evaluations: list[AnswerEvaluation]) -> dict[str, float]:
        """Compute mean scores across a list of :class:`AnswerEvaluation` items."""
        if not evaluations:
            return {
                "faithfulness_score": 0.0,
                "correctness_score": 0.0,
                "context_relevance_score": 0.0,
                "completeness_score": 0.0,
            }
        return {
            "faithfulness_score": float(np.mean([e.faithfulness for e in evaluations])),
            "correctness_score": float(np.mean([e.correctness for e in evaluations])),
            "context_relevance_score": float(np.mean([e.context_relevance for e in evaluations])),
            "completeness_score": float(np.mean([e.completeness for e in evaluations])),
        }

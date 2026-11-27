"""
Validate IR metric implementations against a manually calculated 5-query example.

Usage:
    python scripts/validate_metrics.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.retrieval_metrics import evaluate_retrieval


def main() -> None:
    # 5-query toy dataset with known ground truth
    qrels = {
        "q1": {"d1": 1},                # 1 relevant doc
        "q2": {"d2": 1, "d3": 1},       # 2 relevant docs
        "q3": {"d4": 1},                # 1 relevant doc
        "q4": {"d5": 1, "d6": 1},       # 2 relevant docs
        "q5": {"d7": 1},                # 1 relevant doc
    }

    # Ranked retrieved lists at K=3
    retrieved = {
        "q1": ["d1", "d9", "d8"],       # hit at rank 1 -> R=1.0, P=1/3, RR=1.0, nDCG=1.0
        "q2": ["d9", "d2", "d3"],       # hits at 2,3   -> R=1.0, P=2/3, RR=0.5
        "q3": ["d8", "d9", "d4"],       # hit at rank 3 -> R=1.0, P=1/3, RR=1/3
        "q4": ["d5", "d9", "d8"],       # hit at rank 1 -> R=0.5, P=1/3, RR=1.0
        "q5": ["d8", "d9", "d1"],       # no hit        -> R=0.0, P=0.0, RR=0.0, nDCG=0.0
    }

    report = evaluate_retrieval(retrieved, qrels, k=3)

    expected_recall = (1.0 + 1.0 + 1.0 + 0.5 + 0.0) / 5
    expected_precision = (1 / 3 + 2 / 3 + 1 / 3 + 1 / 3 + 0.0) / 5
    expected_mrr = (1.0 + 0.5 + 1 / 3 + 1.0 + 0.0) / 5

    # Manual nDCG@3
    idcg_2 = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    ndcg_q1 = 1.0
    ndcg_q2 = (1.0 / math.log2(3) + 1.0 / math.log2(4)) / idcg_2
    ndcg_q3 = 1.0 / math.log2(4)
    ndcg_q4 = (1.0 / math.log2(2)) / idcg_2
    ndcg_q5 = 0.0
    expected_ndcg = (ndcg_q1 + ndcg_q2 + ndcg_q3 + ndcg_q4 + ndcg_q5) / 5

    assert math.isclose(report.recall_at_k, expected_recall, rel_tol=1e-6)
    assert math.isclose(report.precision_at_k, expected_precision, rel_tol=1e-6)
    assert math.isclose(report.mrr, expected_mrr, rel_tol=1e-6)
    assert math.isclose(report.ndcg_at_k, expected_ndcg, rel_tol=1e-6)

    print("Metric Validation (5-Query Hand-Calculated Toy Example, K=3)")
    print(f"  Recall@3:    {report.recall_at_k:.6f} (expected {expected_recall:.6f}) [OK]")
    print(f"  Precision@3: {report.precision_at_k:.6f} (expected {expected_precision:.6f}) [OK]")
    print(f"  MRR:         {report.mrr:.6f} (expected {expected_mrr:.6f}) [OK]")
    print(f"  nDCG@3:      {report.ndcg_at_k:.6f} (expected {expected_ndcg:.6f}) [OK]")


if __name__ == "__main__":
    main()

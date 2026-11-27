"""Tests for Pareto frontier, diminishing returns, and plot generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.pareto import (
    best_under_constraint,
    compute_diminishing_returns,
    compute_pareto_mask,
    get_pareto_frontier_2d,
)
from src.analysis.report_generator import build_report_assets


@pytest.fixture
def sample_results_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "experiment_id": "A1",
                "experiment_name": "chunk_128",
                "experiment_group": "A",
                "chunk_size": 128,
                "embedding_model": "bge",
                "top_k": 5,
                "recall_at_k": 0.65,
                "precision_at_k": 0.30,
                "ndcg_at_k": 0.60,
                "mrr": 0.58,
                "retrieval_latency_median_ms": 2.0,
                "memory_peak_mb": 200.0,
                "status": "completed",
            },
            {
                "experiment_id": "A2",
                "experiment_name": "chunk_256",
                "experiment_group": "A",
                "chunk_size": 256,
                "embedding_model": "bge",
                "top_k": 5,
                "recall_at_k": 0.78,
                "precision_at_k": 0.35,
                "ndcg_at_k": 0.74,
                "mrr": 0.70,
                "retrieval_latency_median_ms": 3.0,
                "memory_peak_mb": 250.0,
                "status": "completed",
            },
            {
                # Dominated by A2 (worse quality AND higher latency)
                "experiment_id": "A3",
                "experiment_name": "chunk_512",
                "experiment_group": "A",
                "chunk_size": 512,
                "embedding_model": "bge",
                "top_k": 5,
                "recall_at_k": 0.70,
                "precision_at_k": 0.25,
                "ndcg_at_k": 0.68,
                "mrr": 0.62,
                "retrieval_latency_median_ms": 4.5,
                "memory_peak_mb": 300.0,
                "status": "completed",
            },
            {
                "experiment_id": "C1",
                "experiment_name": "top_1",
                "experiment_group": "C",
                "chunk_size": 256,
                "embedding_model": "bge",
                "top_k": 1,
                "recall_at_k": 0.50,
                "precision_at_k": 0.50,
                "ndcg_at_k": 0.50,
                "mrr": 0.50,
                "retrieval_latency_median_ms": 1.0,
                "memory_peak_mb": 180.0,
                "status": "completed",
            },
            {
                "experiment_id": "C4",
                "experiment_name": "top_10",
                "experiment_group": "C",
                "chunk_size": 256,
                "embedding_model": "bge",
                "top_k": 10,
                "recall_at_k": 0.85,
                "precision_at_k": 0.20,
                "ndcg_at_k": 0.76,
                "mrr": 0.70,
                "retrieval_latency_median_ms": 6.0,
                "memory_peak_mb": 260.0,
                "status": "completed",
            },
        ]
    )


class TestParetoAnalysis:
    def test_pareto_mask_identifies_dominated_point(self, sample_results_df):
        mask = compute_pareto_mask(
            sample_results_df,
            [("retrieval_latency_median_ms", "min"), ("ndcg_at_k", "max")],
        )
        pareto_ids = set(sample_results_df.loc[mask, "experiment_id"])
        assert "A3" not in pareto_ids  # dominated by A2
        assert {"C1", "A1", "A2", "C4"} == pareto_ids

    def test_get_pareto_frontier_sorted(self, sample_results_df):
        frontier = get_pareto_frontier_2d(
            sample_results_df, "retrieval_latency_median_ms", "ndcg_at_k"
        )
        assert list(frontier["experiment_id"]) == ["C1", "A1", "A2", "C4"]

    def test_best_under_constraint(self, sample_results_df):
        best = best_under_constraint(
            sample_results_df,
            quality_col="ndcg_at_k",
            constraint_col="retrieval_latency_median_ms",
            max_constraint=3.5,
        )
        assert best is not None
        assert best["experiment_id"] == "A2"

    def test_diminishing_returns(self, sample_results_df):
        exp_c = sample_results_df[sample_results_df["experiment_group"] == "C"]
        dr = compute_diminishing_returns(exp_c, "top_k", "recall_at_k")
        assert len(dr) == 2
        assert dr["marginal_gain_per_unit"].iloc[1] == pytest.approx((0.85 - 0.50) / 9.0)


class TestReportAssets:
    def test_build_report_assets_creates_figures_and_tables(self, sample_results_df, tmp_dir: Path):
        assets = build_report_assets(
            sample_results_df,
            figures_dir=tmp_dir / "figures",
            tables_dir=tmp_dir / "tables",
        )
        assert len(assets["figures"]) >= 3
        assert len(assets["tables"]) >= 2
        for p in assets["figures"] + assets["tables"]:
            assert p.exists()

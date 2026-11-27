"""
Automated summary table and figure generation from experiment results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.pareto import compute_diminishing_returns, get_pareto_frontier_2d
from src.analysis.plots import generate_all_figures
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def generate_summary_tables(df: pd.DataFrame, tables_dir: str | Path) -> list[Path]:
    """Export per-experiment and Pareto summary CSV/Markdown tables."""
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    completed = df[df["status"] == "completed"].copy() if "status" in df.columns else df.copy()
    if completed.empty:
        logger.warning("No completed experiments to tabulate.")
        return created

    # 1. Master summary CSV
    master_csv = out_dir / "master_results.csv"
    completed.to_csv(master_csv, index=False)
    created.append(master_csv)

    # 2. Pareto-optimal table (nDCG@K vs retrieval latency)
    if "retrieval_latency_median_ms" in completed.columns and "ndcg_at_k" in completed.columns:
        frontier = get_pareto_frontier_2d(
            completed, "retrieval_latency_median_ms", "ndcg_at_k"
        )
        pareto_csv = out_dir / "pareto_latency_quality.csv"
        frontier.to_csv(pareto_csv, index=False)
        created.append(pareto_csv)

    # 3. Diminishing returns for Experiment C (Top-K)
    exp_c = completed[completed["experiment_group"] == "C"]
    if not exp_c.empty and "top_k" in exp_c.columns and "recall_at_k" in exp_c.columns:
        dr = compute_diminishing_returns(exp_c, "top_k", "recall_at_k")
        dr_csv = out_dir / "exp_c_diminishing_returns.csv"
        dr[
            ["experiment_id", "top_k", "recall_at_k", "ndcg_at_k", "retrieval_latency_median_ms", "marginal_gain_per_unit"]
        ].to_csv(dr_csv, index=False)
        created.append(dr_csv)

    return created


def build_report_assets(
    df: pd.DataFrame,
    figures_dir: str | Path = "reports/figures",
    tables_dir: str | Path = "reports/tables",
) -> dict[str, list[Path]]:
    """Generate all report figures and tables from *df*."""
    figs = generate_all_figures(df, figures_dir)
    tables = generate_summary_tables(df, tables_dir)
    return {"figures": figs, "tables": tables}

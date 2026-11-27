"""
Publication-quality Matplotlib and interactive Plotly visualisations
for the RAG Quality-Latency-Memory Frontier.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.analysis.pareto import compute_pareto_mask, get_pareto_frontier_2d
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def save_pareto_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    output_path: str | Path,
    color_col: str = "experiment_group",
) -> Path | None:
    """Save a 2D scatter plot with the Pareto frontier highlighted."""
    sub = df.dropna(subset=[x_col, y_col]).copy()
    if sub.empty:
        logger.warning("Skipping plot %s: no valid rows for (%s, %s)", title, x_col, y_col)
        return None

    pareto_mask = compute_pareto_mask(sub, [(x_col, "min"), (y_col, "max")])
    frontier = sub.loc[pareto_mask].sort_values(by=x_col)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    groups = sub[color_col].fillna("Other").unique() if color_col in sub.columns else ["All"]

    for grp in groups:
        grp_df = sub[sub[color_col] == grp] if color_col in sub.columns else sub
        ax.scatter(grp_df[x_col], grp_df[y_col], label=f"Group {grp}", alpha=0.8, s=65)

    # Frontier line
    if not frontier.empty:
        ax.plot(
            frontier[x_col],
            frontier[y_col],
            color="crimson",
            linestyle="--",
            linewidth=1.8,
            marker="*",
            markersize=11,
            label="Pareto Frontier",
        )
        for _, row in frontier.iterrows():
            ax.annotate(
                str(row.get("experiment_id", "")),
                (row[x_col], row[y_col]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
                fontweight="bold",
                color="crimson",
            )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved figure %s", out)
    return out


def save_group_bar_or_line(
    df: pd.DataFrame,
    group: str,
    x_col: str,
    y_cols: list[str],
    x_label: str,
    y_label: str,
    title: str,
    output_path: str | Path,
) -> Path | None:
    """Save a multi-series line/bar comparison for an experiment group."""
    if x_col not in df.columns or "experiment_group" not in df.columns:
        return None
    sub = df[df["experiment_group"] == group].dropna(subset=[x_col]).copy()
    if sub.empty:
        return None
    sub = sub.sort_values(by=x_col)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for col in y_cols:
        if col in sub.columns and sub[col].notna().any():
            ax.plot(sub[x_col].astype(str), sub[col], marker="o", linewidth=2, label=col)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved figure %s", out)
    return out


def generate_all_figures(df: pd.DataFrame, figures_dir: str | Path) -> list[Path]:
    """Generate the full suite of static figures from *df*."""
    out_dir = Path(figures_dir)
    created: list[Path] = []

    pareto_specs = [
        (
            "retrieval_latency_median_ms",
            "ndcg_at_k",
            "Retrieval Latency (ms)",
            "nDCG@K",
            "Retrieval Quality vs. Retrieval Latency (Pareto Frontier)",
            "pareto_quality_vs_latency.png",
        ),
        (
            "memory_peak_mb",
            "ndcg_at_k",
            "Peak Memory (MB)",
            "nDCG@K",
            "Retrieval Quality vs. Peak Memory (Pareto Frontier)",
            "pareto_quality_vs_memory.png",
        ),
        (
            "e2e_latency_median_ms",
            "faithfulness_score",
            "End-to-End Latency (ms)",
            "Faithfulness Score (1-5)",
            "Answer Faithfulness vs. End-to-End Latency",
            "pareto_answer_vs_e2e_latency.png",
        ),
    ]
    for x, y, xl, yl, title, fname in pareto_specs:
        if x in df.columns and y in df.columns:
            p = save_pareto_scatter(df, x, y, xl, yl, title, out_dir / fname)
            if p:
                created.append(p)

    group_specs = [
        ("A", "chunk_size", ["recall_at_k", "precision_at_k", "ndcg_at_k"], "Chunk Size (tokens)", "Score", "Exp A: Chunk Size vs. Retrieval Quality", "exp_a_chunk_size.png"),
        ("B", "embedding_model", ["recall_at_k", "ndcg_at_k", "mrr"], "Embedding Model", "Score", "Exp B: Embedding Model vs. Retrieval Quality", "exp_b_embedding_models.png"),
        ("C", "top_k", ["recall_at_k", "precision_at_k", "ndcg_at_k"], "Top-K", "Score", "Exp C: Top-K Diminishing Returns", "exp_c_topk.png"),
        ("D", "vector_precision", ["recall_at_k", "ndcg_at_k"], "Vector Precision", "Score", "Exp D: Vector Precision vs. Quality", "exp_d_precision.png"),
        ("E", "index_type", ["recall_at_k", "ndcg_at_k"], "FAISS Index Type", "Score", "Exp E: Index Strategy vs. Quality", "exp_e_index_type.png"),
    ]
    for grp, x, ys, xl, yl, title, fname in group_specs:
        p = save_group_bar_or_line(df, grp, x, ys, xl, yl, title, out_dir / fname)
        if p:
            created.append(p)

    return created


def plotly_pareto_figure(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
) -> go.Figure:
    """Build an interactive Plotly scatter plot with Pareto frontier overlay."""
    sub = df.dropna(subset=[x_col, y_col]).copy()
    if sub.empty:
        return go.Figure().update_layout(title=f"{title} (No data)")

    sub["is_pareto"] = compute_pareto_mask(sub, [(x_col, "min"), (y_col, "max")])
    fig = px.scatter(
        sub,
        x=x_col,
        y=y_col,
        color="experiment_group" if "experiment_group" in sub.columns else None,
        hover_data=["experiment_id", "experiment_name", "embedding_model", "chunk_size", "top_k"],
        labels={x_col: x_label, y_col: y_label},
        title=title,
    )

    frontier = get_pareto_frontier_2d(sub, x_col, y_col)
    if not frontier.empty:
        fig.add_trace(
            go.Scatter(
                x=frontier[x_col],
                y=frontier[y_col],
                mode="lines+markers+text",
                name="Pareto Frontier",
                text=frontier["experiment_id"],
                textposition="top center",
                marker=dict(color="crimson", size=12, symbol="star"),
                line=dict(color="crimson", dash="dash", width=2),
            )
        )
    return fig

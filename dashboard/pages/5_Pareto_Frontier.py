"""Page 5: Pareto Frontier Analysis."""

from __future__ import annotations

import streamlit as st

from dashboard.components.data_loader import load_results_df
from src.analysis.pareto import best_under_constraint, get_pareto_frontier_2d
from src.analysis.plots import plotly_pareto_figure

st.set_page_config(page_title="Pareto Frontier", layout="wide")
st.title("5. Pareto Frontier & Trade-off Analysis")

df = load_results_df(completed_only=True)
if df.empty:
    st.warning("No completed experiments found. Run experiments first to view the Pareto frontier.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    cost_metric = st.selectbox(
        "Cost Metric (Minimize)",
        ["retrieval_latency_median_ms", "memory_peak_mb", "index_size_bytes", "e2e_latency_median_ms"],
        index=0,
    )
with col2:
    quality_metric = st.selectbox(
        "Quality Metric (Maximize)",
        ["ndcg_at_k", "recall_at_k", "mrr", "faithfulness_score"],
        index=0,
    )

fig = plotly_pareto_figure(
    df,
    x_col=cost_metric,
    y_col=quality_metric,
    x_label=cost_metric,
    y_label=quality_metric,
    title=f"Pareto Frontier: {quality_metric} vs. {cost_metric}",
)
st.plotly_chart(fig, use_container_width=True)

frontier = get_pareto_frontier_2d(df, cost_col=cost_metric, quality_col=quality_metric)
st.subheader("Pareto-Optimal Configurations")
if frontier.empty:
    st.info("No valid rows for the selected pair of metrics.")
else:
    st.dataframe(
        frontier[["experiment_id", "experiment_group", "experiment_name", cost_metric, quality_metric]],
        use_container_width=True,
    )

st.subheader("Find Best Configuration Under Resource Budget")
valid_costs = df[cost_metric].dropna()
if not valid_costs.empty:
    min_c, max_c = float(valid_costs.min()), float(valid_costs.max())
    if min_c < max_c:
        budget = st.slider(
            f"Maximum allowed {cost_metric}",
            min_value=min_c,
            max_value=max_c,
            value=max_c,
        )
        best = best_under_constraint(df, quality_col=quality_metric, constraint_col=cost_metric, max_constraint=budget)
        if best is not None:
            st.success(
                f"Best config under {cost_metric} <= {budget:.2f}: "
                f"**{best['experiment_id']} ({best['experiment_name']})** — "
                f"{quality_metric} = {best[quality_metric]:.4f}"
            )
        else:
            st.warning("No configuration satisfies this budget.")

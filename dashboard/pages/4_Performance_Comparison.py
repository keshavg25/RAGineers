"""Page 4: Performance Comparison."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.components.data_loader import load_results_df

st.set_page_config(page_title="Performance Comparison", layout="wide")
st.title("4. Performance Comparison")

df = load_results_df(completed_only=True)
if df.empty:
    st.warning("No completed experiments found. Run experiments first to view comparisons.")
    st.stop()

groups = sorted(df["experiment_group"].dropna().unique())
selected_group = st.selectbox("Select Experiment Group", groups)
sub = df[df["experiment_group"] == selected_group].copy()

axis_map = {
    "A": ("chunk_size", "Chunk Size (tokens)"),
    "B": ("embedding_model", "Embedding Model"),
    "C": ("top_k", "Top-K"),
    "D": ("vector_precision", "Vector Precision"),
    "E": ("index_type", "FAISS Index Type"),
    "F": ("num_documents", "Corpus Size (documents)"),
}
x_col, x_label = axis_map.get(selected_group, ("experiment_id", "Experiment ID"))
sub = sub.sort_values(by=x_col)

col1, col2 = st.columns(2)
with col1:
    fig_q = px.bar(
        sub,
        x=sub[x_col].astype(str),
        y=["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"],
        barmode="group",
        labels={"x": x_label, "value": "Score"},
        title=f"Group {selected_group}: Retrieval Quality Metrics",
    )
    st.plotly_chart(fig_q, use_container_width=True)

with col2:
    fig_sys = px.bar(
        sub,
        x=sub[x_col].astype(str),
        y="retrieval_latency_median_ms",
        color="memory_peak_mb",
        labels={"x": x_label, "retrieval_latency_median_ms": "Median Retrieval Latency (ms)"},
        title=f"Group {selected_group}: Latency & Peak Memory",
    )
    st.plotly_chart(fig_sys, use_container_width=True)

st.dataframe(sub, use_container_width=True)

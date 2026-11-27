"""Page 1: Project Overview."""

from __future__ import annotations

import streamlit as st

from dashboard.components.data_loader import load_results_df

st.set_page_config(page_title="Project Overview", layout="wide")
st.title("1. Project Overview")

st.subheader("Central Research Question")
st.info(
    "How do chunking strategies, embedding models, vector representations, and retrieval "
    "configurations affect the quality, latency, memory consumption, and computational efficiency "
    "of a RAG system, and where does additional retrieval quality stop being worth its systems cost?"
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Research Objectives")
    st.markdown(
        """
        - Build a modular, reproducible end-to-end RAG pipeline.
        - Evaluate chunking sizes (128, 256, 512, 1024 tokens).
        - Compare open-source embedding models (`MiniLM`, `BGE-Base`, `E5-Large`).
        - Measure Top-K diminishing returns (K = 1, 3, 5, 10, 20).
        - Quantify vector precision (`float32`, `float16`, `int8`) & PCA projection trade-offs.
        - Compare FAISS indexing strategies (`Flat`, `HNSW`, `IVF-Flat`, `IVF-SQ8`).
        - Identify Pareto-optimal configurations under resource budgets.
        """
    )

with col2:
    st.subheader("System Architecture")
    st.code(
        """
Document Ingestion -> Preprocessing -> Token Chunking
        |                                     |
        v                                     v
Query Embedding  <-  FAISS Vector Index  <-  Dense Embeddings
        |
        v
Top-K Retrieval -> Context Formatting -> LLM Generation (Ollama / Sheshnag)
        |
        v
Evaluation & Profiling (IR Metrics + Latency + Memory + SQLite ResultStore)
        """.strip(),
        language="text",
    )

st.subheader("Experiment Summary")
df = load_results_df(completed_only=True)
if df.empty:
    st.warning("No completed experiments recorded yet. Run `python scripts/run_experiments.py --all` to populate results.")
else:
    st.dataframe(
        df[["experiment_id", "experiment_group", "experiment_name", "recall_at_k", "ndcg_at_k", "retrieval_latency_median_ms", "memory_peak_mb"]],
        use_container_width=True,
    )

"""
Streamlit dashboard entry point for Mapping the Quality-Latency-Memory
Frontier in Retrieval-Augmented Generation.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.data_loader import load_results_df

st.set_page_config(
    page_title="RAG Quality-Latency-Memory Frontier",
    page_icon="📊",
    layout="wide",
)

st.title("Mapping the Quality–Latency–Memory Frontier in RAG")
st.markdown(
    """
    Welcome to the **RAG Systems Research Dashboard**. Use the sidebar to navigate across the 7 pages:

    1. **Project Overview** — Research question, objectives, architecture, and experiment summary.
    2. **RAG Playground** — Upload documents, tune chunking/embedding/Top-K, and inspect answers & latencies.
    3. **Experiment Config** — Inspect configurations and launch single or batch experiments.
    4. **Performance Comparison** — Interactive comparisons across Experiments A–F.
    5. **Pareto Frontier** — Quality vs. latency/memory trade-offs and optimal configuration finder.
    6. **Experiment Results** — Full metrics table, error logs, and CSV/JSON exports.
    7. **Methodology** — Dataset, models, hardware, random seeds, and reproducibility guide.
    """
)

df = load_results_df()
col1, col2, col3 = st.columns(3)
col1.metric("Total Recorded Experiments", len(df))
completed = int((df["status"] == "completed").sum()) if not df.empty and "status" in df.columns else 0
col2.metric("Completed Experiments", completed)
failed = int((df["status"] == "failed").sum()) if not df.empty and "status" in df.columns else 0
col3.metric("Failed Experiments", failed)

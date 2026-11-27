"""Page 7: Methodology & Reproducibility."""

from __future__ import annotations

import streamlit as st

from src.utils.hardware import get_hardware_info

st.set_page_config(page_title="Methodology & Reproducibility", layout="wide")
st.title("7. Methodology & Reproducibility")

st.subheader("Dataset")
st.markdown(
    """
    - **Primary Dataset:** SciFact (BEIR Benchmark)
    - **Corpus:** 5,183 PubMed biomedical abstracts
    - **Evaluation Queries:** 300 expert-annotated scientific claims (test split)
    - **Ground Truth:** 339 binary relevance judgments (`qrels/test.tsv`)
    - **License:** CC BY-SA 4.0
    """
)

st.subheader("Evaluation Methodology")
st.markdown(
    """
    - **Retrieval Metrics:** Recall@K, Precision@K, MRR, and nDCG@K (verified on a 5-query hand-calculated toy example).
    - **Answer Quality:** LLM-as-Judge (Faithfulness, Correctness, Context Relevance, Completeness on a 1–5 scale), cross-checked with human evaluation on a subset.
    - **Systems Metrics:** Warm-up runs + repeated measurements (`num_runs=3`), median/P50/P95 latency (`time.perf_counter`), peak memory (`tracemalloc` + `psutil` + CUDA VRAM), index size on disk, and QPS.
    - **Random Seed:** Fixed global seed (`42`) across Python, NumPy, and PyTorch.
    """
)

st.subheader("Current Hardware & Software Environment")
hw = get_hardware_info()
st.json(hw)

st.subheader("Reproduction Commands")
st.code(
    """
# 1. Prepare dataset
python scripts/prepare_dataset.py

# 2. Run all experiments (with resumption)
python scripts/run_experiments.py --all --resume

# 3. Export results & generate report figures/tables
python scripts/collect_results.py
python scripts/generate_report.py
    """.strip(),
    language="bash",
)

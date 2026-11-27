"""Page 3: Experiment Configuration & Execution."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.data_loader import get_system_config, load_results_df
from src.experiments.config_generator import generate_experiment_configs

st.set_page_config(page_title="Experiment Config", layout="wide")
st.title("3. Experiment Configuration")

sys_cfg = get_system_config()
configs = generate_experiment_configs(
    baseline_path=sys_cfg.resolve_path("configs/baseline.yaml"),
    experiments_path=sys_cfg.resolve_path("configs/experiments.yaml"),
    include_stretch=True,
)

rows = [
    {
        "ID": c.experiment_id,
        "Group": c.experiment_group,
        "Name": c.experiment_name,
        "Chunk Size": c.chunking.chunk_size,
        "Overlap": c.chunking.chunk_overlap,
        "Embedding Model": c.embedding.model_name.value,
        "Dim": c.embedding.effective_dimension,
        "Precision": c.retrieval.vector_precision.value,
        "Index": c.retrieval.index_type.value,
        "Top-K": c.retrieval.top_k,
        "Corpus Mult": c.corpus_multiplier,
    }
    for c in configs
]

st.subheader(f"Configured Experiment Matrix ({len(rows)} Configurations)")
group_filter = st.multiselect(
    "Filter by Experiment Group",
    options=sorted({r["Group"] for r in rows}),
    default=sorted({r["Group"] for r in rows}),
)
filtered_df = pd.DataFrame([r for r in rows if r["Group"] in group_filter])
st.dataframe(filtered_df, use_container_width=True)

st.subheader("Run Experiments via CLI")
selected_id = st.selectbox("Select Configuration ID", [r["ID"] for r in rows])
pilot_mode = st.checkbox("Pilot mode (50 queries)", value=True)
cmd = f"python scripts/run_experiments.py --config {selected_id}" + (" --pilot" if pilot_mode else "")
st.code(cmd, language="bash")

st.subheader("Current Execution Status")
res_df = load_results_df()
if res_df.empty:
    st.info("No experiment runs recorded in SQLite yet.")
else:
    st.dataframe(
        res_df[["experiment_id", "experiment_group", "status", "num_queries", "error_message", "completed_at"]],
        use_container_width=True,
    )

"""Page 6: Experiment Results & Export."""

from __future__ import annotations

import streamlit as st

from dashboard.components.data_loader import load_results_df

st.set_page_config(page_title="Experiment Results", layout="wide")
st.title("6. Experiment Results & Exports")

df = load_results_df()
if df.empty:
    st.info("No experiment results recorded yet.")
    st.stop()

status_filter = st.multiselect(
    "Filter by Status",
    options=sorted(df["status"].dropna().unique()),
    default=sorted(df["status"].dropna().unique()),
)
filtered = df[df["status"].isin(status_filter)]

st.dataframe(filtered, use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    st.download_button(
        "Download CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="rag_experiment_results.csv",
        mime="text/csv",
    )
with c2:
    st.download_button(
        "Download JSON",
        data=filtered.to_json(orient="records", indent=2).encode("utf-8"),
        file_name="rag_experiment_results.json",
        mime="application/json",
    )

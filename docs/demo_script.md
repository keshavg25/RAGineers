# Final Demonstration Script

1. **Start Services**
   - Ensure Ollama is running (`ollama serve`) with `llama3.1:8b` pulled.
   - Launch dashboard: `streamlit run dashboard/app.py`.

2. **Page 1: Project Overview**
   - Present the central research question, architecture diagram, and recorded experiment summary.

3. **Page 2: RAG Playground**
   - Upload a sample `.txt`/`.md` document (or paste a scientific abstract).
   - Select `BAAI/bge-base-en-v1.5`, chunk size `256`, Top-K `5`.
   - Click **Build Index** and note embedding + index build time.
   - Ask a question, inspect the generated answer, retrieved chunks, similarity scores, retrieval latency (ms), and total latency (ms).

4. **Page 4: Performance Comparison**
   - Walk through Experiment A (Chunk Size), Experiment B (Embedding Models), Experiment C (Top-K diminishing returns), Experiment D (Vector Precision), and Experiment E (FAISS Index Type).

5. **Page 5: Pareto Frontier**
   - Show **nDCG@K vs. Retrieval Latency** and **nDCG@K vs. Peak Memory**.
   - Point out dominated configurations vs. Pareto-optimal configurations.
   - Move the **Resource Budget** slider to demonstrate selecting the best configuration under a strict latency or memory cap.

6. **Page 6 & 7: Results Export & Reproducibility**
   - Export results to CSV/JSON on Page 6.
   - Show hardware specs, random seeds (`42`), and exact CLI reproduction commands on Page 7.

# Mapping the Quality–Latency–Memory Frontier in Retrieval-Augmented Generation (RAG)

> **Academic Research Report Template**  
> All quantitative results in Sections 6–7 must be populated exclusively from actual experimental runs stored in `experiments/results/experiments.db` (via `scripts/collect_results.py` and `scripts/generate_report.py`). Do not insert estimated or fabricated numbers.

---

## Abstract
Retrieval-Augmented Generation (RAG) improves factual grounding of Large Language Models (LLMs) by conditioning generation on retrieved external passages, but introduces coupled systems trade-offs across retrieval quality, response latency, and memory footprint. This project presents a controlled, reproducible experimental platform evaluating 25 configurations across chunk size, embedding model, Top-K retrieval depth, vector precision/dimensionality, FAISS indexing strategy, and corpus scale on the SciFact (BEIR) benchmark. Using Pareto frontier and diminishing-returns analysis, we identify non-dominated configurations and determine where additional retrieval quality ceases to justify its computational cost.

## 1. Introduction & Problem Statement
Deploying RAG in resource-constrained or latency-sensitive environments requires balancing competing objectives: smaller chunks or higher Top-K alter context precision and LLM token load; larger embedding models improve semantic recall at higher compute and storage cost; approximate vector indices and quantization reduce latency and RAM at potential recall degradation.

### Central Research Question
> *How do chunking strategies, embedding models, vector representations, and retrieval configurations affect the quality, latency, memory consumption, and computational efficiency of a RAG system, and where does additional retrieval quality stop being worth its systems cost?*

### Hypotheses
- **H1 (Chunk Size):** Smaller chunks (128–256 tokens) improve retrieval precision but may degrade answer completeness due to lost context.
- **H2 (Embedding Model):** Larger embedding models improve retrieval recall with diminishing returns relative to embedding time and index size.
- **H3 (Top-K):** Increasing Top-K beyond K = 5–10 yields negligible recall gains while increasing latency and context token count.
- **H4 (Vector Precision):** Quantizing `float32` vectors to `int8` (SQ8) reduces index memory by ~4× with ≤ 5% recall degradation.
- **H5 (Indexing Strategy):** `HNSW` achieves near-exact recall with sub-linear search latency compared to `Flat`, at higher RAM overhead.

## 2. System Architecture & Technology Stack
See [architecture.md](../docs/architecture.md) for the end-to-end pipeline diagram and local/Sheshnag separation.
- **Core:** Python, Pydantic, Tiktoken, Sentence-Transformers, FAISS, PyTorch
- **LLM:** Ollama (`llama3.1:8b`) locally; Sheshnag Batch API for overnight batch generation
- **Monitoring & UI:** SQLite (`ResultStore`), FastAPI, Streamlit, Matplotlib, Plotly

## 3. Dataset & Evaluation Methodology
See [methodology.md](../docs/methodology.md).
- **Dataset:** SciFact (BEIR) — 5,183 PubMed abstracts, 300 test queries, 339 qrels.
- **Metrics:** Recall@K, Precision@K, MRR, nDCG@K, Faithfulness/Correctness/Relevance (LLM-as-Judge + human subset), Median/P50/P95 Latency, Peak RAM/VRAM, Index Size, QPS.

## 4. Experimental Configurations
Defined in `configs/baseline.yaml` and `configs/experiments.yaml` (25 configurations across Experiments A–F).

## 5. Hardware & Software Environment
Automatically captured per run via `src/utils/hardware.py` (`get_hardware_info()`):
- **Reference Machine:** Intel Core i9-14900K, 64 GB RAM, NVIDIA RTX 5080 (16 GB VRAM), Samsung 990 PRO 2 TB NVMe, Windows 11.

## 6. Measured Results & Figures
> *Run `python scripts/run_experiments.py --all` followed by `python scripts/generate_report.py` to populate `reports/tables/master_results.csv` and `reports/figures/*.png`, then insert observed tables and figures here.*

- `reports/figures/exp_a_chunk_size.png`
- `reports/figures/exp_b_embedding_models.png`
- `reports/figures/exp_c_topk.png`
- `reports/figures/exp_d_precision.png`
- `reports/figures/exp_e_index_type.png`

## 7. Pareto Frontier & Diminishing-Returns Analysis
> *Insert observed Pareto-optimal configurations from `reports/tables/pareto_latency_quality.csv` and `reports/figures/pareto_quality_vs_latency.png`, `pareto_quality_vs_memory.png`.*

## 8. Discussion & Limitations
- **LLM-as-Judge:** Scores are indicative proxies and must be interpreted alongside human evaluation.
- **Corpus Scale:** SciFact (5,183 abstracts) is modest; Experiment F extrapolates scaling via corpus replication rather than distinct documents.
- **Hardware Specificity:** Absolute latency numbers depend on CPU/GPU hardware; relative rankings and Pareto trade-offs are the primary scientific takeaway.

## 9. Conclusion & Future Work
Summarize which hypotheses (H1–H5) were supported or refuted by the measured data and identify the recommended Pareto-optimal configuration under typical latency/memory budgets.

## References
1. Thakur, N., et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. NeurIPS.
2. Wadden, D., et al. (2020). *Fact or Fiction: Verifying Scientific Claims*. EMNLP (SciFact).
3. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale similarity search with GPUs (FAISS)*. IEEE TBD.
4. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
5. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.

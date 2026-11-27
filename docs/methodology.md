# Experimental Methodology

## 1. Dataset Selection: SciFact (BEIR)

- **Corpus:** 5,183 PubMed biomedical abstracts (`corpus.jsonl`)
- **Queries:** 300 expert-annotated scientific claims (`queries.jsonl`, test split)
- **Ground Truth:** 339 binary relevance judgments (`qrels/test.tsv`)
- **License:** CC BY-SA 4.0
- **Why SciFact:** Provides human-annotated query-to-document relevance without synthetic ground truth, exercises chunking on multi-sentence abstracts, and enables rapid iteration across 25+ configurations.

## 2. Controlled Variables (Baseline)

When varying a single experimental axis, all other variables are held at:
- Chunk size: `256` tokens, overlap: `50` tokens (`cl100k_base`)
- Embedding model: `BAAI/bge-base-en-v1.5` (768d, L2-normalized)
- Vector precision: `float32`
- Index type: `FAISS Flat` (exact L2)
- Top-K: `5`
- LLM: `llama3.1:8b` via Ollama (`temperature=0.0`, `seed=42`)

## 3. Retrieval & Systems Metrics

- **IR Metrics:** Recall@K, Precision@K, MRR, nDCG@K (verified on a 5-query hand-calculated toy example via `scripts/validate_metrics.py`).
- **Retrieval Latency vs. End-to-End Latency:** Retrieval latency measures query embedding + FAISS search only; End-to-End latency additionally includes prompt formatting + LLM token generation.
- **Measurement Protocol:** Warm-up runs (`warmup_runs=1`) followed by repeated trials (`num_runs=3`), reporting median, P50, and P95 latencies, peak RAM (`tracemalloc` + `psutil`), CUDA VRAM peak, index size on disk, and QPS.
- **LLM-as-Judge Limitations:** Automated faithfulness/correctness/relevance scores (1–5) are indicative proxies subject to verbosity and judge-model biases, and are cross-checked with human evaluation on a subset.

## 4. Pareto Frontier Analysis

A configuration $p$ is **Pareto-optimal** if no other configuration $q$ is at least as good on all objectives (e.g., higher `ndcg_at_k`, lower `retrieval_latency_median_ms` or `memory_peak_mb`) and strictly better on at least one.

<div align="center">

# Mapping the Quality–Latency–Memory Frontier in Retrieval-Augmented Generation (RAG)

*A controlled, reproducible ML Systems Engineering benchmark quantifying when additional retrieval quality stops justifying its latency, memory, and compute cost.*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-005571)](https://github.com/facebookresearch/faiss)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-12%20Modules-2EA44F?logo=pytest&logoColor=white)](tests/)

</div>

---

> *Central Research Question*  
> How do chunking strategies, embedding models, vector representations, Top-K retrieval depth, and FAISS indexing strategies jointly affect retrieval quality, answer quality, latency, memory consumption, and computational efficiency in a RAG system — and where does additional retrieval quality stop being worth its systems cost?

### Presentation Navigation

1. [Context & Problem Statement](#1-context--problem-statement)
2. [Experimental Setup & Rigour](#2-experimental-setup--rigour)
3. [Key Findings, Trade-Off Curves & Where Things Break](#3-key-findings-trade-off-curves--where-things-break)
4. [Live Demo: One-Command Main Result Regeneration](#4-live-demo-one-command-main-result-regeneration)
5. [Practical Recommendations & Honest Limitations](#5-practical-recommendations--honest-limitations)
6. [Conceptual Understanding & Viva Q&A](#6-conceptual-understanding--viva-qa)
7. [Quick Start, Architecture & Team Division](#7-quick-start-architecture--team-division)

---

## 1. Context & Problem Statement

Retrieval-Augmented Generation (RAG) grounds Large Language Models (LLMs) in external knowledge by retrieving relevant passages at query time rather than relying solely on parametric weights. However, deploying a RAG pipeline is *not* a simple chatbot task — every retrieval knob introduces coupled systems trade-offs:

- *Smaller chunks* increase vector count $N_{\text{chunks}}$ (more index memory and scan latency) and can split multi-sentence claims, while *larger chunks* risk diluting semantic focus and inflating LLM prompt tokens.
- *Larger embedding models* increase embedding time, VRAM/RAM footprint, and vector dimensionality $D$ ($O(D)$ index size and scan cost) without guaranteeing better domain retrieval.
- *Higher Top-K* improves recall at diminishing marginal returns while flooding the downstream LLM context window with mostly irrelevant chunks.
- *Vector compression (int8, PCA) and approximate nearest-neighbour (ANN) indices (HNSW, IVF)* trade exactness or CPU dequantization cycles for memory and search speed.

Rather than guessing defaults, this project builds a *controlled benchmarking platform* to measure the true *Quality–Latency–Memory Pareto frontier* on real human-annotated relevance judgments.

### System Architecture

text
                         LOCAL PIPELINE & SYSTEMS PROFILER
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ Corpus (SciFact) ─► Preprocessing ─► Token Chunking (tiktoken cl100k_base) │
  │                          │                                                 │
  │                          ▼                                                 │
  │                    Dense Embeddings (GPU/CPU) ─► FAISS Index (.faiss)      │
  │                          │                              ▲                  │
  │ User Query ─► Query Embedding ─► Similarity Search (Top-K)                 │
  │                    │                                                       │
  │                    ├─► IR Evaluation (Recall@K, Precision@K, MRR, nDCG@K)  │
  │                    ├─► Systems Profiler (Median/P50/P95 ms, QPS, RAM/VRAM) │
  │                    └─► Prompt Construction ─► LLM (Ollama / Sheshnag)      │
  │                                                      │                     │
  │ SQLite ResultStore (experiments.db) ◄────────────────┴─► LLMJudge (1–5)    │
  └────────────────────────────────────────────────────────────────────────────┘


- *Local Execution ([src/](src/)):* Document ingestion, preprocessing, token chunking, embedding generation, FAISS indexing/search, latency/memory/QPS profiling, FastAPI ([backend/main.py](backend/main.py)), and the 7-page Streamlit dashboard ([dashboard/app.py](dashboard/app.py)).
- *Sheshnag Separation ([src/sheshnag/](src/sheshnag/)):* The university GPU batch platform (https://sheshnag.dau.ac.in) is an asynchronous text-generation service (/v1/files, /v1/batches), *not* a FAISS or Python benchmarking host. Accordingly, our architecture keeps all retrieval/systems measurements local and isolates batch LLM generation/judging behind an optional OpenAI-compatible layer with local Ollama (llama3.1:8b) fallback.

---

## 2. Experimental Setup & Rigour

### A. Dataset Selection (No Synthetic Ground Truth)

| Property | Value |
|---|---|
| *Dataset* | *SciFact* (BEIR benchmark format, CC BY-SA 4.0) |
| *Corpus Size* | *5,183* PubMed biomedical abstracts (data/raw/scifact/corpus.jsonl) |
| *Test Queries* | *300* expert-written scientific claims (queries.jsonl, filtered to queries with ground truth) |
| *Relevance Labels* | *339* binary human-annotated qrels pairs (qrels/test.tsv) |
| *Why SciFact?* | Real expert-annotated query-to-document labels (no synthetic LLM-generated ground truth), multi-sentence abstracts that stress chunking boundaries, and fast enough to run 21+ full-corpus controlled experiments reproducibly. |

### B. Controlled Baseline (Held Fixed)

Defined in [configs/baseline.yaml](configs/baseline.yaml). Whenever one independent variable is tested in Groups *A–F, **every other variable is locked* to this baseline:

| Controlled Parameter | Fixed Baseline Value | Source / Rationale |
|---|---|---|
| *Chunk Size / Overlap* | 256 tokens / 50 tokens (~20%) | tiktoken (cl100k_base) — aligned with token limits rather than characters |
| *Embedding Model* | BAAI/bge-base-en-v1.5 (768d, 109M params) | Mid-tier retrieval model; L2-normalized; "Represent this sentence: " query prefix |
| *Vector Precision* | float32 (native 768d) | Exact IEEE-754 representation, no projection |
| *FAISS Index Type* | Flat (IndexFlatL2) | Exact brute-force L2 search (100% recall ceiling for that embedding) |
| *Top-K Depth* | K = 5 | Standard RAG retrieval depth |
| *LLM & Generation* | llama3.1:8b (temperature=0.0, max_tokens=512) | Deterministic decoding via Ollama (http://localhost:11434/v1) |
| *Random Seed* | 42 | Fixed across Python, NumPy, PyTorch CPU/CUDA (src/utils/seeds.py) |

### C. Experimental Matrix (What We Varied)

Defined in [configs/experiments.yaml](configs/experiments.yaml) — *25 total configurations* (21 core in Groups *A–E* + 4 stretch scalability configs in Group *F*):

| Group | Independent Variable | Config IDs & Levels Tested | Hypothesis Tested |
|---|---|---|---|
| *A* | Chunk Size (overlap ~20%) | A1: 128/25, *A2: 256/50, A3: 512/100, A4: 1024/200 | **H1:* Smaller chunks improve precision but lose context |
| *B* | Embedding Model | B1: all-MiniLM-L6-v2 (22.7M, 384d), *B2: bge-base-en-v1.5* (109M, 768d), B3: e5-large-v2 (335M, 1024d) | *H2:* Larger models improve recall with diminishing systems returns |
| *C* | Top-K Depth | C1: 1, C2: 3, *C3: 5, C4: 10, C5: 20 | **H3:* Gains plateau past K=5–10 while downstream cost grows |
| *D* | Precision & PCA Dim | *D1: float32 768d, D2: float16 768d, D3: int8 (SQ8) 768d, D4: PCA 384d, D5: PCA 256d | **H4:* int8 cuts memory ~4× with ≤5% recall loss |
| *E* | FAISS Index Type | *E1: Flat, E2: HNSW32 (efSearch=64), E3: IVF256,Flat (nprobe=16), E4: IVF256,SQ8 | **H5:* HNSW delivers near-exact recall with sub-linear search time |
| *F* | Corpus Scale (stretch) | *F1: 1× (5,183), F2: 2× (10.4K), F3: 5× (25.9K), F4: 10× (51.8K) | Latency & memory scaling under corpus growth *(not yet executed) |

> *Note:* Bold IDs (A2, B2, C3, D1, E1, F1) all represent the *identical baseline configuration*, providing cross-group sanity verification across runs (Recall@5 = 0.7583, nDCG@5 = 0.6866 across every single baseline copy).

### D. How We Measured & Validated Metrics

1. *Retrieval Quality Metrics ([src/evaluation/retrieval_metrics.py](src/evaluation/retrieval_metrics.py)):*
   - *Recall@K:* $\frac{|\text{Retrieved}_{1:K} \cap \text{Rel}|}{|\text{Rel}|}$ — fraction of ground-truth documents recovered in Top-K.
   - *Precision@K:* $\frac{|\text{Retrieved}_{1:K} \cap \text{Rel}|}{K}$ — fraction of Top-K slots that are relevant.
   - *MRR:* $\frac{1}{|Q|}\sum_{q \in Q}\frac{1}{\text{rank}_q}$ — reciprocal rank of the first relevant document.
   - *nDCG@K:* $\frac{\text{DCG}@K}{\text{IDCG}@K}$ with exponential gain $\frac{2^{\text{rel}}-1}{\log_2(\text{rank}+1)}$ — our primary position-aware quality metric.
   - *Statistical Uncertainty:* 95% confidence interval half-widths (1.96 * std(ddof=1) / sqrt(n)) are computed in RetrievalMetricsReport (recall_ci95, ndcg_ci95) across the 300 test queries (note: not yet stored in SQLite columns; see [Limitations](#5-practical-recommendations--honest-limitations)).
   - *Hand-Calculated Verification:* python scripts/validate_metrics.py verifies all four metric formulas to 1e-6 precision against a manually solved 5-query toy example (q1–q5, K=3).

2. *Latency, Throughput & Memory Profiling ([src/benchmarking/](src/benchmarking/)):*
   - *Warm-up & Repeated Trials:* Every configuration executes warmup_runs = 1 followed by num_runs = 3 timed runs per query across all 300 queries (900 timed retrievals per config). Each query's latency is its 3-run median, and corpus-wide *Median / P50 / P95* are computed across queries (compute_latency_stats).
   - *Retrieval vs. End-to-End Latency:* retrieval_latency_*_ms times **only** query embedding + FAISS search (RAGPipeline.retrieve); e2e_latency_*_ms adds prompt formatting + autoregressive LLM generation (RAGPipeline.query).
   - *Throughput:* Sequential QPS and CPU utilization (psutil.cpu_percent) over a full 300-query pass (measure_throughput).
   - *Memory & Storage:* MemoryTracker records Python heap peak via tracemalloc (memory_peak_mb), CUDA VRAM peak via torch.cuda.max_memory_allocated (gpu_memory_peak_mb), process RSS (rss_before_mb / rss_after_mb), and exact serialized .faiss file size on disk (index_size_bytes).

3. *Answer Quality Protocol ([src/evaluation/answer_metrics.py](src/evaluation/answer_metrics.py)):*
   - LLMJudge scores generated answers (1–5) on *faithfulness, **correctness, **context relevance, and **completeness*, designed to be cross-checked against a manually labelled subset because LLM judges exhibit verbosity and position bias.
   - Current Status: The 21 recorded experiments in experiments_export.csv were executed in *retrieval-only mode* (without --with-llm), so answer quality columns and e2e_latency_* are currently null.

4. *Recorded Hardware & Software Environment (captured per run in hardware_info_json):*
   - *CPU:* Intel 24-core / 32-thread (Intel64 Family 6 Model 183 Stepping 1, 3200 MHz base) | *RAM:* 63.8 GB
   - *GPU:* NVIDIA GeForce RTX 5080 (15.9 GB VRAM, CUDA 12.8)
   - *OS / Runtime:* Windows 10/11 (AMD64), Python 3.10.0, torch 2.11.0+cu128, sentence-transformers 6.3.0, faiss-cpu 1.16.0 (CPU vector search, GPU embedding encoding)

---

## 3. Key Findings, Trade-Off Curves & Where Things Break

### Master Experimental Results (SciFact, 300 Test Queries, 5,183 Documents)

All numbers below come directly from [reports/tables/master_results.csv](reports/tables/master_results.csv) (generated from [experiments/results/experiments.db](experiments/results/experiments.db)):

| ID | Group | Variant | Chunks | Recall@K | Prec@K | MRR | nDCG@K | Med Lat (ms) | P95 Lat (ms) | QPS | Peak Heap (MB) | Index Size (MB) | Embed (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *A1* | A | chunk_128 | 17,459 | 0.7526 | 0.1673 | 0.6771 | 0.6897 | 6.91 | 7.27 | 147.6 | 600.1 | 51.1 | 34.60 |
| *A2* | A | chunk_256 (base) | 9,304 | 0.7583 | 0.1687 | 0.6728 | 0.6866 | 5.65 | 5.95 | 176.4 | 452.3 | 27.3 | 23.76 |
| *A3* ★ | A | chunk_512 | 5,580 | *0.7979* | *0.1780* | *0.6820* | *0.7045* | 5.01 | 5.41 | 196.4 | 450.4 | 16.3 | 30.26 |
| *A4* ★ | A | chunk_1024 | 5,194 | 0.7946 | 0.1773 | 0.6799 | 0.7024 | 4.86 | 5.25 | 203.5 | 450.2 | 15.2 | 20.98 |
| *B1* ★ | B | all-MiniLM-L6-v2 | 9,304 | 0.7227 | 0.1560 | 0.5982 | 0.6219 | *3.17* | *3.37* | *314.3* | *120.6* | 13.6 | 28.99 |
| *B2* | B | bge-base-en-v1.5 (base) | 9,304 | 0.7583 | 0.1687 | 0.6728 | 0.6866 | 5.70 | 6.07 | 174.0 | 452.3 | 27.3 | 23.77 |
| *B3* | B | e5-large-v2 | 9,304 | 0.7456 | 0.1633 | 0.6599 | 0.6757 | 9.30 | 9.84 | 107.7 | 1313.7 | 36.3 | 238.22 |
| *C1* | C | top_1 | 9,304 | 0.5683 | *0.6000* | 0.6000 | 0.6000 | 5.70 | 6.03 | 173.8 | 452.2 | 27.3 | 24.44 |
| *C2* | C | top_3 | 9,304 | 0.7246 | 0.2633 | 0.6650 | 0.6735 | 5.65 | 5.91 | 176.6 | 452.3 | 27.3 | 24.25 |
| *C3* | C | top_5 (base) | 9,304 | 0.7583 | 0.1687 | 0.6728 | 0.6866 | 5.63 | 5.95 | 176.6 | 452.4 | 27.3 | 24.31 |
| *C4* | C | top_10 | 9,304 | 0.8327 | 0.0933 | 0.6842 | 0.7145 | 5.82 | 6.21 | 173.6 | 452.3 | 27.3 | 24.42 |
| *C5* ★ | C | top_20 | 9,304 | *0.8877* | 0.0503 | *0.6887* | *0.7307* | 5.78 | 6.20 | 171.2 | 452.3 | 27.3 | 24.36 |
| *D1* | D | float32 768d (base) | 9,304 | 0.7583 | 0.1687 | 0.6728 | 0.6866 | 5.71 | 6.04 | 174.5 | 452.4 | 27.3 | 25.07 |
| *D2* | D | float16 768d (sim) | 9,304 | 0.7583 | 0.1687 | 0.6728 | 0.6866 | 5.76 | 6.17 | 168.7 | 452.3 | 27.3* | 23.91 |
| *D3* | D | int8 (SQ8) 768d | 9,304 | 0.7583 | 0.1687 | 0.6746 | 0.6880 | *18.39* | *19.24* | *67.6* | 452.3 | *6.8* | 23.90 |
| *D4* | D | PCA 384d (float32) | 9,304 | 0.7578 | 0.1687 | 0.6681 | 0.6836 | 6.24 | 6.75 | 158.9 | 452.3 | 13.6 | 25.18 |
| *D5* | D | PCA 256d (float32) | 9,304 | 0.7446 | 0.1647 | 0.6603 | 0.6731 | 6.03 | 6.63 | 165.7 | 452.3 | 9.1 | 24.31 |
| *E1* | E | Flat (base) | 9,304 | 0.7583 | 0.1687 | 0.6728 | 0.6866 | 5.71 | 6.01 | 172.5 | 452.3 | 27.3 | 23.97 |
| *E2* ★ | E | HNSW32 | 9,304 | 0.7550 | 0.1680 | 0.6694 | 0.6832 | 4.67 | 4.98 | 212.4 | 452.3 | 29.7 | 24.29 |
| *E3* ★ | E | IVF256,Flat | 9,304 | 0.7393 | 0.1640 | 0.6622 | 0.6738 | *4.54* | *4.83* | *217.1* | 452.3 | 27.6 | 24.33 |
| *E4* | E | IVF256,SQ8 | 9,304 | 0.7393 | 0.1640 | 0.6622 | 0.6738 | 5.32 | 5.67 | 188.5 | 452.3 | *7.2* | 24.35 |

> ★ = Pareto-optimal on *nDCG@K vs. Retrieval Latency*. Index Size in MiB (bytes / 1,048,576). * D2 upcasts float16 -> float32 before adding to IndexFlatL2 (see [Limitations](#5-practical-recommendations--honest-limitations)).

---

### Pareto Frontier: Quality vs. Latency & Quality vs. Memory

| Quality vs. Retrieval Latency | Quality vs. Peak Python Memory |
|---|---|
| ![Pareto Quality vs Latency](reports/figures/pareto_quality_vs_latency.png) | ![Pareto Quality vs Memory](reports/figures/pareto_quality_vs_memory.png) |

From [reports/tables/pareto_latency_quality.csv](reports/tables/pareto_latency_quality.csv), *only 6 of 21 configurations* sit on the *nDCG@K vs. Retrieval Latency* Pareto frontier:

1. *B1 (all-MiniLM-L6-v2):* Ultra-fast & lightweight floor — 3.17 ms, 314.3 QPS, 120.6 MB heap, nDCG@5 = 0.6219.
2. *E3 (IVF256,Flat):* Fastest bge-base index — 4.54 ms, nDCG@5 = 0.6738 (+0.0519 nDCG for +1.37 ms).
3. *E2 (HNSW32):* Sub-linear graph search — 4.67 ms, nDCG@5 = 0.6832 (99.5% of exact Flat nDCG, 18% faster).
4. *A4 (chunk_1024):* Coherent whole-abstract chunks — 4.86 ms, nDCG@5 = 0.7024, 15.2 MB index.
5. *A3 (chunk_512):* *Best efficiency/quality sweet spot* — 5.01 ms, nDCG@5 = 0.7045, Recall@5 = 0.7979, 16.3 MB index.
6. *C5 (top_20):* Maximum retrieval ceiling — 5.78 ms, nDCG@20 = 0.7307, Recall@20 = 0.8877 (at the cost of 4× larger LLM context).

Everything else (A1, A2/B2/C3/D1/E1, B3, C1, C2, D2, D3, D4, D5, E4) is *strictly dominated* on Latency × nDCG (note: D3 and E4 still win on *disk index size* at 6.8–7.2 MB, and B1, A4, A3, C4, C5 form the *Peak Memory* frontier).

---

### Deep-Dive Findings by Experiment (Trade-Off Curves & Breaking Points)

#### 1. Experiment A — Chunk Size (128 → 1024 tokens): Hypothesis H1 Refuted on Abstracts

![Exp A Chunk Size](reports/figures/exp_a_chunk_size.png)

- *Measured Trade-Off:* Increasing chunk size from 128 (A1) to 512 (A3) *simultaneously improves every metric: Recall@5 rises 0.7526 → 0.7979, nDCG@5 rises 0.6897 → 0.7045, chunk count drops **3.1×* (17,459 → 5,580), index size shrinks *3.1×* (51.1 MB → 16.3 MB), and latency drops *27.5%* (6.91 ms → 5.01 ms). Moving to 1024 (A4) plateaus (0.7024 nDCG).
- *Why & Where It Breaks:* SciFact consists of PubMed abstracts (~200–350 tokens). At 128 tokens, abstracts shatter into 3–4 fragments: (a) scientific claims lose their quantitative evidence across split boundaries, and (b) multiple chunks from the same abstract occupy Top-5 slots before aggregate_to_doc_scores() deduplicates to unique doc_id`s, wasting recall. At `512 tokens, almost every abstract fits intact in a single vector (5,580 chunks for 5,183 docs).

#### 2. Experiment B — Embedding Models: Bigger Is Not Better (E5-Large Dominated)

![Exp B Embedding Models](reports/figures/exp_b_embedding_models.png)

- *Measured Trade-Off:* Switching from MiniLM-L6 (B1, 22.7M, 384d) to BGE-Base (B2, 109M, 768d) raises nDCG@5 from 0.6219 → 0.6866 (+10.4%) for +2.53 ms search latency. Scaling further to E5-Large (B3, 335M, 1024d) *degrades* nDCG@5 to 0.6757 while exploding embedding time *10.0×* (23.8 s → 238.2 s), Python heap peak *2.9×* (452.3 MB → 1313.7 MB), and search latency *1.63×* (5.70 ms → 9.30 ms).
- *Why & Where It Breaks:* Because faiss.IndexFlatL2 scans every vector in $O(N \cdot D)$, jumping 384d → 768d → 1024d scales index size and latency linearly (13.6 MB → 27.3 MB → 36.3 MB; 3.17 ms → 5.70 ms → 9.30 ms), while 335M transformer layers inflate encoding time 10×. On SciFact claims, BGE-Base's retrieval-tuned representation already captures the semantic signal, making E5-Large *strictly Pareto-dominated*.

#### 3. Experiment C — Top-K Depth (K = 1 → 20): 14× Marginal Return Collapse

![Exp C Top-K Diminishing Returns](reports/figures/exp_c_topk.png)

From [reports/tables/exp_c_diminishing_returns.csv](reports/tables/exp_c_diminishing_returns.csv):

| Config | Top-K | Recall@K | Precision@K | MRR | nDCG@K | Marginal Recall Gain ($\Delta R / \Delta K$) | Med Lat (ms) |
|---|---|---|---|---|---|---|---|
| C1 | 1 | 0.5683 | *0.6000* | 0.6000 | 0.6000 | — | 5.70 |
| C2 | 3 | 0.7246 | 0.2633 | 0.6650 | 0.6735 | *+0.0782* / slot | 5.65 |
| C3 | 5 | 0.7583 | 0.1687 | 0.6728 | 0.6866 | +0.0169 / slot | 5.63 |
| C4 | 10 | 0.8327 | 0.0933 | 0.6842 | 0.7145 | +0.0149 / slot | 5.82 |
| C5 | 20 | *0.8877* | *0.0503* | 0.6887 | 0.7307 | *+0.0055* / slot (14× drop) | 5.78 |

- *Where Things Break:* Vector search latency stays flat (5.63–5.82 ms) because Flat scans all 9,304 vectors regardless of $K$. The hidden bottleneck is *downstream LLM context: at K=20, Precision drops to **5.0%* (19 of 20 retrieved chunks are non-relevant!), multiplying prompt tokens ~4× over K=5 and increasing LLM prefill latency and distraction risk. Beyond *K=5–10, marginal recall gain collapses **14×* and MRR saturates (0.684 → 0.689).

#### 4. Experiment D — Vector Precision & PCA: The int8 CPU Latency Trap

![Exp D Vector Precision](reports/figures/exp_d_precision.png)

- *Measured Trade-Off:* int8 Scalar Quantization (D3, IndexScalarQuantizer QT_8bit) cuts index storage *4.0×* (27.3 MB → 6.8 MB) with *0.0% recall loss* (0.7583) and nDCG@5 = 0.6880, confirming the memory-vs-accuracy part of *H4. **However, median retrieval latency jumps 3.22× (5.71 ms → 18.39 ms) and CPU spikes from 5.4% to 100.0%!*
- *Why It Breaks:* On CPU, IndexFlatL2 computes distances over contiguous float32 arrays using hardware AVX2 SIMD FMA instructions. IndexScalarQuantizer(QT_8bit) must unpack and dequantize every 8-bit integer code back into float32 on the fly during full-corpus scans, turning a memory-bandwidth workload into a CPU-bound bottleneck.
- *PCA Alternative (D4, D5):* Projecting 768d → 384d via PCA cuts index size *2.0×* (13.6 MB) with virtually no quality drop (nDCG = 0.6836, -0.0030) and only +0.53 ms latency (6.24 ms). At 256d (D5), index size drops *3.0×* (9.1 MB) at nDCG = 0.6731.

#### 5. Experiment E — FAISS Index Strategy: IVF,SQ8 Solves the int8 Trap

![Exp E Index Type](reports/figures/exp_e_index_type.png)

- *Measured Trade-Off:*
  - HNSW32 (E2): *18% faster* (4.67 ms, 212.4 QPS) and 0.6832 nDCG (99.5% of exact Flat), at +8.8% index size (29.7 MB for graph links) and *37× slower build* (191.3 ms vs 5.2 ms).
  - IVF256,Flat (E3): Fastest search (4.54 ms, 217.1 QPS) with -0.0128 nDCG (0.6738).
  - IVF256,SQ8 (E4): *3.8× smaller index (7.2 MB) AND faster than Flat (5.32 ms, 188.5 QPS)!*
- *Why & What Limits It:* IVF256,SQ8 restricts SQ8 dequantization to only nprobe = 16 out of sqrt(9304) = 96 Voronoi cells (~16.7% of vectors), cutting D3's 18.39 ms CPU penalty down to 5.32 ms while keeping 4× compression. Note that on a 9,304-vector corpus, brute-force Flat is already 5.7 ms, so ANN speedups here are modest (~1 ms); at 100K–1M+ vectors, Flat degrades linearly while HNSW and IVF maintain sub-10 ms search.

---

## 4. Live Demo: One-Command Main Result Regeneration

### Regenerate All Main Results, Tables & Pareto Figures (One Command)

Run all 21 core experiments (Groups A–E on 300 SciFact queries), export SQLite → CSV/JSON, and regenerate every figure and Pareto table in [reports/](reports/):

bash
python scripts/run_experiments.py --all --no-resume && python scripts/collect_results.py && python scripts/generate_report.py


(On Windows PowerShell 5.1, replace && with ;.)

### Quick 30-Second Viva / Classroom Commands

bash
# 1. Verify IR metrics against the 5-query hand-calculated toy example
python scripts/validate_metrics.py

# 2. Fast 50-query pilot run of the winning efficiency config (A3: chunk_512)
python scripts/run_experiments.py --config A3 --pilot --no-resume

# 3. Launch the 7-page interactive Streamlit dashboard (Playground + Pareto Explorer)
python -m streamlit run dashboard/app.py


---

## 5. Practical Recommendations & Honest Limitations

### Decision Guide: Which Configuration Should You Deploy?

| Deployment Constraint | Recommended Config | Measured Trade-Off (SciFact) |
|---|---|---|
| *Best Overall Sweet Spot* | *A3 (BGE-Base, chunk_512, Flat, K=5)* | nDCG = 0.7045, Recall = 0.7979, 5.01 ms, 16.3 MB index |
| *High-Recall QA (LLM budget allows)* | *A3 + K=10 (extrapolated from C4)* | C4 hits 0.8327 Recall at 5.82 ms before K=20 precision collapse |
| *Strict Edge / RAM Budget (<150 MB heap)* | *B1 (MiniLM-L6, 384d, Flat, K=5)* | 120.6 MB heap, 3.17 ms (314 QPS), 13.6 MB index, nDCG = 0.6219 |
| *Tight Disk / Index Size (<8 MB) + Fast CPU Search* | *E4 (BGE-Base, IVF256,SQ8)* | 7.2 MB index (3.8× smaller), 5.32 ms, nDCG = 0.6738 (avoids D3 CPU penalty) |
| *Avoid* | *B3 (E5-Large) & D3 (Flat+SQ8 on CPU)* | B3 is dominated on all axes; D3 is 3.2× slower than Flat on CPU |

### Honest Limitations

1. *Retrieval-Only Persisted Runs:* All 21 completed rows in [experiments_export.csv](experiments/results/experiments_export.csv) evaluate retrieval and systems efficiency. End-to-end LLM latency (e2e_latency_*) and LLMJudge answer scores (--with-llm + human validation subset) are implemented in [src/rag/](src/rag/) and [src/evaluation/answer_metrics.py](src/evaluation/answer_metrics.py) but have not yet been executed across the matrix.
2. *float16 (D2) Does Not Save Storage:* apply_precision_to_vectors() in [src/retrieval/index_builder.py](src/retrieval/index_builder.py) casts float32 → float16 → float32 before adding to IndexFlatL2, so D2 tests rounding noise (27.3 MB index, identical to D1) rather than native QT_fp16 2× storage savings.
3. *Python Heap vs. Native C++ Memory:* memory_peak_mb logs tracemalloc peak Python allocations during ingest(), which excludes native C++ FAISS buffers and PyTorch C++ allocators (rss_before_mb/rss_after_mb are captured by MemoryTracker but not persisted to SQLite).
4. *Confidence Intervals Not Persisted to SQLite:* evaluate_retrieval() computes 95% CIs (recall_ci95, ndcg_ci95), but ResultStore stores point estimates (recall_at_k, ndcg_at_k) without error-bar columns.
5. *PCA Projection State Is In-Memory Only:* In D4/D5, Embedder._pca is fitted during ingest() and not serialized with {ID}.faiss, so reloading D4/D5 from disk cannot transform new queries without re-fitting.
6. *Chunk-to-Doc Aggregation & MRR Cutoff:* VectorSearcher.aggregate_to_doc_scores() collapses multiple retrieved chunks from the same doc_id (so top_k chunks can yield fewer than K unique documents), and evaluate_retrieval() computes reciprocal_rank(..., k=None).
7. *OFAT Design & Unexecuted Stretch Group F:* Varying one parameter at a time isolates causal effects cleanly, but leaves combined optima (e.g., chunk_512 + K=10 + HNSW32) untested, and Group F (replicated 5K–50K corpus scaling) has not yet been run.

---

## 6. Conceptual Understanding & Viva Q&A

Key questions for individual conceptual defense:

<details>
<summary><strong>1. Why did chunk_512 (A3) beat chunk_128 (A1) on both quality AND speed, contradicting H1?</strong></summary>

SciFact documents are short PubMed abstracts (~200–350 tokens). At 128 tokens, abstracts split into 17,459 fragments: claims are separated from supporting evidence, and IndexFlatL2 must scan 3.1× more vectors (6.91 ms vs 5.01 ms). At 512 tokens, almost every abstract stays whole (5,580 chunks for 5,183 docs), maximizing semantic coherence and shrinking the index. *What would change this?* On long multi-page PDFs (10–50 pages), 1024-token chunks would mix unrelated sections and hurt precision, making 256–512 clearly superior to 1024.

</details>

<details>
<summary><strong>2. Why did int8 (D3) become 3.2× SLOWER than float32 (D1) despite being 4× smaller?</strong></summary>

IndexFlatL2 scans contiguous float32 vectors using CPU AVX2 SIMD instructions. IndexScalarQuantizer(QT_8bit) stores 1-byte quantized codes to save 4× memory (6.8 MB), *but dequantizes every candidate vector back to float32 in software during distance computation*. On a small 9,304-vector index that already fits in L3 cache, dequantization compute dominates memory bandwidth. Pairing SQ8 with IVF256 (E4) skips ~83% of vectors via Voronoi clustering, restoring speed (5.32 ms) while keeping 3.8× compression.

</details>

<details>
<summary><strong>3. Why is retrieval latency flat across K=1..20 (C1–C5), and where does the real cost of K=20 hit?</strong></summary>

In FAISS, finding the top K=1 vs. K=20 distances in a 9,304-vector scan performs the same vector dot-products and only changes a tiny priority heap (5.70 ms → 5.78 ms). *Where it breaks:* Passing K=20 chunks to an LLM feeds ~4× more prompt tokens—with Precision@20 = 0.0503 (95% noise!)—driving quadratic attention prefill latency and risking "lost-in-the-middle" hallucinations.

</details>

<details>
<summary><strong>4. Why did BGE-Base outperform E5-Large on SciFact, and why do their prefixes differ?</strong></summary>

BAAI/bge-base-en-v1.5 (109M, 768d) was instruction-tuned with "Represent this sentence: " on the query side specifically for asymmetric retrieval, whereas intfloat/e5-large-v2 (335M, 1024d) uses "query: " and "passage: " prefixes. Model architecture/training mixture matters more than raw parameter count on specialized biomedical claims—plus 1024d adds 33% more index size and 10× slower embedding (238 s vs 24 s).

</details>

<details>
<summary><strong>5. How do Flat, HNSW32, and IVF256 differ algorithmically, and when would Flat fail?</strong></summary>

- Flat: Exhaustive $O(N \cdot D)$ scan — 100% recall, 5.7 ms at 9K chunks, fails SLA at >500K–1M chunks.
- HNSW32: Multi-layer navigable small-world graph ($O(\log N)$ hops) — 4.67 ms with 99.5% recall retention, but stores graph edges (29.7 MB) and takes 37× longer to build (191 ms).
- IVF256: $k$-means Voronoi partitioning (nlist = min(256, sqrt(N)) = 96 cells here, probing nprobe = 16) — fastest at 4.54 ms (IVF,Flat), with minor boundary recall loss (0.7393).

</details>

<details>
<summary><strong>6. What would change our experimental results?</strong></summary>

1. *Corpus Scale (10K → 1M+ chunks):* Flat latency would grow linearly to hundreds of milliseconds while HNSW and IVF would stay in single-digit ms.
2. *GPU FAISS Index (faiss-gpu):* GPU parallel matrix scans or specialized int8 tensor cores would change the D3 CPU dequantization bottleneck.
3. *Including End-to-End LLM Generation:* Retrieval latency (3–18 ms) is <1% of typical LLM generation (500–3,000 ms), shifting the Top-K and chunk_size trade-offs sharply toward concise, high-precision context (K=3–5).

</details>

---

## 7. Quick Start, Architecture & Team Division

### Setup & Verification

bash
git clone https://github.com/keshavg29/mlse-project.git
cd mlse-project
python -m venv venv
venv\Scripts\activate              # Windows (or: source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
copy .env.example .env            # Optional: configure Ollama / Sheshnag

python scripts/prepare_dataset.py # Downloads SciFact (BEIR mirror + HF fallback)
python scripts/validate_metrics.py
python -m pytest tests/ -v        # Run all 12 automated test modules


### Services (Dashboard & API)

bash
python -m streamlit run dashboard/app.py          # 7-page interactive UI (port 8501)
uvicorn backend.main:app --reload --port 8000     # FastAPI REST API (port 8000)


### Repository Structure & Documentation

| Path | Purpose |
|---|---|
| [configs/](configs/) | baseline.yaml, experiments.yaml (A–F), models.yaml, system.yaml |
| [src/](src/) | Core modules: ingestion, preprocessing, chunking, embeddings, retrieval, rag, evaluation, benchmarking, experiments, analysis, sheshnag |
| [scripts/](scripts/) | prepare_dataset.py, validate_metrics.py, run_experiments.py, collect_results.py, generate_report.py |
| [backend/main.py](backend/main.py) | FastAPI REST endpoints (/health, /experiments/*, /rag/*) |
| [dashboard/](dashboard/) | 7-page Streamlit app (Overview, RAG Playground, Config, Comparison, Pareto, Results, Methodology) |
| [reports/](reports/) | [final_report.md](reports/final_report.md), [figures/](reports/figures/), [tables/](reports/tables/) |
| [docs/](docs/) | [architecture.md](docs/architecture.md), [methodology.md](docs/methodology.md), [setup.md](docs/setup.md), [demo_script.md](docs/demo_script.md), [viva_questions.md](docs/viva_questions.md) |
| [tests/](tests/) | 12 pytest modules covering ingestion, chunking, FAISS, IR metrics, judge, benchmarking, runner, Pareto, Sheshnag, FastAPI, and dashboard smoke checks |

### Four-Member Team Division

| Member | Role | Core Modules & Viva Ownership |
|---|---|---|
| *Member 1* | Dataset & Evaluation Engineer | SciFact loading/preprocessing (src/ingestion/, src/preprocessing/), IR metrics & CI verification (src/evaluation/, scripts/validate_metrics.py), LLMJudge & human validation protocol |
| *Member 2* | Retrieval & Embedding Engineer | Token chunking (src/chunking/), MiniLM/BGE/E5 embeddings & PCA (src/embeddings/), FAISS indices & quantization (src/retrieval/) |
| *Member 3* | RAG & Backend Engineer | End-to-end RAG pipeline & prompts (src/rag/), Ollama client, FastAPI service (backend/main.py), 7-page Streamlit dashboard (dashboard/) |
| *Member 4* | Systems & Research Engineer | Experiment matrix & resumable orchestration (src/experiments/), latency/memory/QPS profiling (src/benchmarking/), Sheshnag integration (src/sheshnag/), Pareto frontier & report generation (src/analysis/, reports/) |
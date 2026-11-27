# System Architecture

## 1. End-to-End Pipeline & Experiment Monitoring

```
DOCUMENT INGESTION (src/ingestion/loader.py)
        │
        ▼
PREPROCESSING (src/preprocessing/preprocessor.py)
        │
        ▼
TOKEN CHUNKING ENGINE (src/chunking/chunker.py)
        │
        ▼
EMBEDDING GENERATION (src/embeddings/embedder.py)
        │
        ▼
FAISS VECTOR INDEX (src/retrieval/index_builder.py)
        │
        ├────────────────────────────────────┐
        │                                    │
USER QUESTION                                │
        │                                    │
        ▼                                    │
QUERY EMBEDDING ──► SIMILARITY SEARCH ◄──────┘
                    (src/retrieval/searcher.py)
                           │
                           ▼
                    TOP-K RETRIEVAL
                           │
                           ▼
                    PROMPT CONSTRUCTION (src/rag/prompt.py)
                           │
                           ▼
                    LLM ANSWER GENERATION (src/rag/llm_client.py)
                           │
                           ▼
                    FINAL ANSWER + METRICS
```

In parallel, `src/experiments/runner.py` and `src/experiments/batch_runner.py` record configuration metadata, retrieval metrics, answer quality scores, latency percentiles, peak memory, index size, and errors into SQLite (`src/experiments/result_store.py`).

## 2. Local vs. Sheshnag Separation

- **Local Execution:** Ingestion, preprocessing, chunking, dense embedding generation, FAISS index construction/search, latency/memory/throughput profiling, and the FastAPI/Streamlit UI.
- **Sheshnag Batch API (`src/sheshnag/`):** Asynchronous OpenAI-compatible JSONL batch text generation (`/v1/files` + `/v1/batches`) for large-scale answer generation and LLM-as-Judge evaluation.
- **Fallback:** Every experiment and evaluation runs locally via Ollama (`llama3.1:8b`) if Sheshnag is unavailable.

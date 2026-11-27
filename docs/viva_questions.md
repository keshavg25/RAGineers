# Viva Questions & Answers

1. **What is the central research question of your project?**  
   How chunking strategy, embedding model, vector precision, Top-K depth, and FAISS index type jointly affect retrieval quality, answer faithfulness, latency, and memory in RAG—and where additional quality stops justifying its systems cost.

2. **Why did you choose SciFact over Natural Questions or HotpotQA?**  
   SciFact (5,183 abstracts, 300 test claims, 339 qrels) provides expert-annotated relevance labels, avoids synthetic ground truth, and is small enough to run 25 controlled configurations reproducibly.

3. **How does token-based chunking differ from character-based chunking?**  
   Token-based chunking (`tiktoken`) aligns directly with embedding model context limits (e.g., 256 tokens for MiniLM, 512 for BGE/E5), preventing silent truncation surprises.

4. **Why do BGE and E5 require prefixes while MiniLM does not?**  
   BGE (`Represent this sentence: `) and E5 (`query: ` / `passage: `) were trained with asymmetric instruction/prefix tokens to distinguish short queries from longer passages.

5. **What is the difference between retrieval latency and end-to-end latency?**  
   Retrieval latency covers query embedding + vector search (typically single-digit milliseconds). End-to-end latency adds prompt construction and autoregressive LLM generation (hundreds to thousands of milliseconds).

6. **How do `Flat`, `HNSW`, and `IVF` indices trade off speed, memory, and recall?**  
   `Flat` is exact (100% recall) with linear $O(N)$ scan. `HNSW` uses a navigable small-world graph for sub-linear search at higher RAM cost (storing graph edges). `IVF` partitions space via $k$-means into `nlist` cells and probes `nprobe` cells, trading recall for speed and smaller memory when combined with `SQ8`.

7. **How does `int8` (SQ8) quantization save memory, and what is the trade-off?**  
   Each 32-bit float dimension (4 bytes) is quantized to an 8-bit integer (1 byte) using per-dimension min-max bounds, reducing vector storage ~4× at the cost of slight quantization error.

8. **What is the difference between native embedding dimension reduction and PCA projection?**  
   Native dimension is determined by the model architecture (384/768/1024). PCA projection learns a linear orthogonal transformation on corpus embeddings to project into a lower subspace (e.g., 768 → 256), trading semantic variance for storage/speed.

9. **What is a Pareto-optimal configuration?**  
   A configuration that cannot be improved on one objective (e.g., higher nDCG@K) without worsening another objective (e.g., higher latency or memory). Dominated configurations are strictly worse on at least one objective and no better on others.

10. **How did you validate your IR metrics?**  
    We implemented Recall@K, Precision@K, MRR, and nDCG@K and verified them against a 5-query hand-calculated toy example (`scripts/validate_metrics.py`) as well as automated `pytest` unit tests.

11. **What are the limitations of LLM-as-a-Judge?**  
    LLM judges can exhibit verbosity bias, position bias, and sensitivity to prompt wording or judge model capability. We treat their scores as indicative and cross-check with human evaluation.

12. **How does your system handle Sheshnag vs. local execution?**  
    Sheshnag only provides OpenAI-compatible batch text generation (`/v1/files`, `/v1/batches`). All ingestion, embedding, FAISS indexing, and systems benchmarking run locally, with Ollama as a full local fallback for LLM generation.

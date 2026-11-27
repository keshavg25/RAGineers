"""Page 2: Interactive RAG Playground."""

from __future__ import annotations

import streamlit as st

from src.config import (
    ChunkingConfig,
    EmbeddingConfig,
    EmbeddingModelName,
    ExperimentConfig,
    IndexType,
    LLMConfig,
    RetrievalConfig,
)
from src.ingestion.loader import Document
from src.rag.pipeline import RAGPipeline

st.set_page_config(page_title="RAG Playground", layout="wide")
st.title("2. Interactive RAG Playground")

with st.sidebar:
    st.header("Pipeline Configuration")
    model_choice = st.selectbox(
        "Embedding Model",
        [m.value for m in EmbeddingModelName],
        index=1,
    )
    chunk_size = st.select_slider("Chunk Size (tokens)", options=[128, 256, 512, 1024], value=256)
    chunk_overlap = st.slider("Chunk Overlap (tokens)", min_value=0, max_value=min(200, chunk_size - 16), value=min(50, chunk_size // 5))
    index_type = st.selectbox("FAISS Index", [i.value for i in IndexType], index=0)
    top_k = st.slider("Top-K", min_value=1, max_value=20, value=5)
    generate_ans = st.checkbox("Generate LLM Answer (requires Ollama)", value=True)

st.subheader("Step 1: Provide Documents")
uploaded_files = st.file_uploader("Upload .txt or .md documents", type=["txt", "md"], accept_multiple_files=True)
pasted_text = st.text_area(
    "Or paste sample text here",
    height=140,
    placeholder="Paste scientific or technical text to index...",
)

if st.button("Build Index", type="primary"):
    docs: list[Document] = []
    if uploaded_files:
        for f in uploaded_files:
            content = f.read().decode("utf-8", errors="replace").strip()
            if content:
                docs.append(Document(doc_id=f.name, title=f.name, text=content))
    if pasted_text.strip():
        docs.append(Document(doc_id="pasted_doc", title="Pasted Document", text=pasted_text.strip()))

    if not docs:
        st.error("Please upload at least one file or paste text.")
    else:
        with st.spinner("Chunking, embedding, and building FAISS index..."):
            cfg = ExperimentConfig(
                experiment_id="playground",
                experiment_name="playground",
                chunking=ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
                embedding=EmbeddingConfig(model_name=EmbeddingModelName(model_choice)),
                retrieval=RetrievalConfig(index_type=IndexType(index_type), top_k=top_k),
                llm=LLMConfig(),
            )
            pipe = RAGPipeline(config=cfg)
            stats = pipe.ingest(docs)
            st.session_state["playground_pipeline"] = pipe
            st.success(
                f"Indexed {stats['num_documents']} docs -> {stats['num_chunks']} chunks "
                f"(embed: {stats['embedding_time_s']:.2f}s, index: {stats['index_build_time_s']:.3f}s)"
            )

st.subheader("Step 2: Ask a Question")
question = st.text_input("Question", placeholder="Ask something about your uploaded documents...")

if st.button("Run Query") and question.strip():
    pipe: RAGPipeline | None = st.session_state.get("playground_pipeline")
    if pipe is None:
        st.warning("Build the index first in Step 1.")
    else:
        try:
            with st.spinner("Retrieving and generating answer..."):
                ans = pipe.query(question.strip(), top_k=top_k, generate_answer=generate_ans)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Retrieval Latency", f"{ans.retrieval_latency_ms:.2f} ms")
            c2.metric("Generation Latency", f"{ans.generation_latency_ms:.1f} ms")
            c3.metric("Total Latency", f"{ans.total_latency_ms:.1f} ms")
            c4.metric("Context Tokens", ans.context_token_count)

            if generate_ans:
                st.markdown("### Generated Answer")
                st.write(ans.answer)

            st.markdown("### Retrieved Chunks")
            for hit in ans.retrieved_chunks:
                with st.expander(f"Rank {hit.rank} | {hit.chunk.chunk_id} | Score: {hit.score:.4f} | Tokens: {hit.chunk.token_count}"):
                    st.write(hit.chunk.text)
        except Exception as exc:
            st.error(f"Query failed: {exc}")

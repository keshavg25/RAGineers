"""
Prompt construction templates for Retrieval-Augmented Generation.
"""

from __future__ import annotations

from src.retrieval.searcher import SearchResult

SYSTEM_PROMPT = (
    "You are a precise scientific question-answering assistant. "
    "Answer the user's question using ONLY the provided context passages. "
    "If the context does not contain enough information to answer, state that clearly. "
    "Cite passage numbers like [1], [2] when referencing facts."
)


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks into numbered context passages."""
    if not results:
        return "No relevant context was retrieved."

    blocks: list[str] = []
    for hit in results:
        title_part = f" ({hit.chunk.title})" if hit.chunk.title else ""
        blocks.append(
            f"[{hit.rank}] Document {hit.chunk.doc_id}{title_part}:\n{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def build_rag_messages(
    question: str,
    results: list[SearchResult],
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build OpenAI-format chat messages for RAG answer generation."""
    context = format_context(results)
    user_content = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

"""
Document and query text preprocessing utilities.

Performs deterministic, reversible text normalisation (Unicode NFC,
control-character stripping, whitespace collapsing) and filters out
empty or duplicate records.
"""

from __future__ import annotations

import re
import unicodedata

from src.ingestion.loader import Document, Query
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """
    Normalise Unicode, strip control characters, and collapse excessive whitespace.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_CHAR_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def preprocess_documents(
    documents: list[Document],
    deduplicate: bool = True,
) -> list[Document]:
    """
    Clean document titles and bodies, dropping empty or duplicate documents.
    """
    cleaned: list[Document] = []
    seen_ids: set[str] = set()

    for doc in documents:
        if deduplicate and doc.doc_id in seen_ids:
            continue
        title = clean_text(doc.title)
        text = clean_text(doc.text)
        if not text and not title:
            continue
        seen_ids.add(doc.doc_id)
        cleaned.append(
            Document(
                doc_id=doc.doc_id,
                title=title,
                text=text,
                metadata=dict(doc.metadata),
            )
        )

    dropped = len(documents) - len(cleaned)
    if dropped > 0:
        logger.info("Preprocessed %d documents (dropped=%d)", len(cleaned), dropped)
    return cleaned


def preprocess_queries(
    queries: list[Query],
    deduplicate: bool = True,
) -> list[Query]:
    """Clean query texts and optionally deduplicate by query_id."""
    cleaned: list[Query] = []
    seen_ids: set[str] = set()

    for q in queries:
        if deduplicate and q.query_id in seen_ids:
            continue
        text = clean_text(q.text)
        if not text:
            continue
        seen_ids.add(q.query_id)
        cleaned.append(Query(query_id=q.query_id, text=text, metadata=dict(q.metadata)))

    return cleaned

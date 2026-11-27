"""
Document, query, and relevance-judgment (qrels) loaders.

Supports loading BEIR-formatted datasets (JSONL + TSV) as well as
individual text/markdown files uploaded in the RAG Playground.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """A raw or preprocessed source document."""

    doc_id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Return title + text combined for indexing."""
        if self.title:
            return f"{self.title}\n{self.text}".strip()
        return self.text.strip()


@dataclass
class Query:
    """An evaluation or user query."""

    query_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_beir_corpus(path: str | Path, limit: int | None = None) -> list[Document]:
    """
    Load documents from a BEIR ``corpus.jsonl`` file.

    Parameters
    ----------
    path : str or Path
        Path to ``corpus.jsonl``.
    limit : int, optional
        Maximum number of documents to load (useful for pilot runs).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    docs: list[Document] = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                logger.warning("Malformed JSON in %s line %d: %s", path, line_no, exc)
                skipped += 1
                continue

            doc_id = str(record.get("_id", "")).strip()
            text = str(record.get("text", "")).strip()
            title = str(record.get("title", "")).strip()

            if not doc_id or (not text and not title):
                skipped += 1
                continue

            docs.append(
                Document(
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    metadata=record.get("metadata", {}),
                )
            )
            if limit is not None and len(docs) >= limit:
                break

    logger.info("Loaded %d documents from %s (skipped=%d)", len(docs), path, skipped)
    return docs


def load_beir_queries(path: str | Path, limit: int | None = None) -> list[Query]:
    """Load queries from a BEIR ``queries.jsonl`` file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Queries file not found: {path}")

    queries: list[Query] = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                logger.warning("Malformed JSON in %s line %d: %s", path, line_no, exc)
                skipped += 1
                continue

            qid = str(record.get("_id", "")).strip()
            text = str(record.get("text", "")).strip()
            if not qid or not text:
                skipped += 1
                continue

            queries.append(Query(query_id=qid, text=text))
            if limit is not None and len(queries) >= limit:
                break

    logger.info("Loaded %d queries from %s (skipped=%d)", len(queries), path, skipped)
    return queries


def load_beir_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """
    Load BEIR qrels TSV into ``{query_id: {doc_id: relevance_score}}``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Qrels file not found: {path}")

    qrels: dict[str, dict[str, int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            if line_no == 1 and parts[0].lower() in ("query-id", "query_id", "qid"):
                continue
            if len(parts) < 3:
                logger.warning("Skipping malformed qrel line %d: %s", line_no, line)
                continue
            qid, did = parts[0].strip(), parts[1].strip()
            try:
                score = int(parts[2])
            except ValueError:
                logger.warning("Non-integer qrel score on line %d: %s", line_no, line)
                continue
            qrels.setdefault(qid, {})[did] = score

    logger.info("Loaded qrels for %d queries from %s", len(qrels), path)
    return qrels


def load_text_files(paths: list[str | Path]) -> list[Document]:
    """Load plain text or markdown files as Document objects."""
    docs: list[Document] = []
    for p in paths:
        path = Path(p)
        if not path.exists() or not path.is_file():
            logger.warning("Skipping missing or non-file path: %s", path)
            continue
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            logger.warning("Skipping empty file: %s", path)
            continue
        docs.append(
            Document(
                doc_id=path.stem,
                title=path.name,
                text=content,
                metadata={"source": str(path)},
            )
        )
    return docs

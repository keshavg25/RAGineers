"""Tests for document ingestion and preprocessing."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.loader import (
    Document,
    Query,
    load_beir_corpus,
    load_beir_qrels,
    load_beir_queries,
    load_text_files,
)
from src.preprocessing.preprocessor import (
    clean_text,
    preprocess_documents,
    preprocess_queries,
)


class TestLoaders:
    def test_load_beir_corpus(self, sample_corpus_jsonl: Path):
        docs = load_beir_corpus(sample_corpus_jsonl)
        assert len(docs) == 3
        assert docs[0].doc_id == "doc1"
        assert "Machine Learning" in docs[0].title

    def test_load_beir_corpus_limit(self, sample_corpus_jsonl: Path):
        docs = load_beir_corpus(sample_corpus_jsonl, limit=2)
        assert len(docs) == 2

    def test_load_beir_corpus_missing_file(self, tmp_dir: Path):
        with pytest.raises(FileNotFoundError):
            load_beir_corpus(tmp_dir / "missing.jsonl")

    def test_load_beir_queries(self, sample_queries_jsonl: Path):
        queries = load_beir_queries(sample_queries_jsonl)
        assert len(queries) == 3
        assert queries[0].query_id == "q1"

    def test_load_beir_qrels(self, sample_qrels_tsv: Path):
        qrels = load_beir_qrels(sample_qrels_tsv)
        assert qrels == {"q1": {"doc1": 1}, "q2": {"doc2": 1}, "q3": {"doc3": 1}}

    def test_load_text_files(self, tmp_dir: Path):
        p1 = tmp_dir / "note.txt"
        p1.write_text("Hello RAG world", encoding="utf-8")
        p2 = tmp_dir / "empty.txt"
        p2.write_text("   ", encoding="utf-8")

        docs = load_text_files([p1, p2, tmp_dir / "nonexistent.txt"])
        assert len(docs) == 1
        assert docs[0].text == "Hello RAG world"


class TestPreprocessor:
    def test_clean_text_collapses_spaces_and_control_chars(self):
        raw = "Hello   world\x00!\r\n\r\n\r\nNext   line"
        assert clean_text(raw) == "Hello world !\n\nNext line"

    def test_preprocess_documents_deduplicates_and_drops_empty(self):
        docs = [
            Document(doc_id="d1", title="T1", text="Body one"),
            Document(doc_id="d1", title="T1", text="Duplicate"),
            Document(doc_id="d2", title="", text="   "),
        ]
        cleaned = preprocess_documents(docs)
        assert len(cleaned) == 1
        assert cleaned[0].doc_id == "d1"

    def test_preprocess_queries(self):
        queries = [
            Query(query_id="q1", text="  What   is RAG? "),
            Query(query_id="q1", text="Duplicate"),
            Query(query_id="q2", text="   "),
        ]
        cleaned = preprocess_queries(queries)
        assert len(cleaned) == 1
        assert cleaned[0].text == "What is RAG?"

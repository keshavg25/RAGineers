"""FastAPI backend tests and Streamlit dashboard smoke tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from src.rag.llm_client import LLMResponse

client = TestClient(app)


class _APIMockEmbedder:
    def __init__(self, config=None):
        self.dimension = 16

    def embed_chunks(self, chunks, show_progress=False):
        return np.ones((len(chunks), self.dimension), dtype=np.float32)

    def embed_query(self, query):
        return np.ones((1, self.dimension), dtype=np.float32)


class _APIMockLLM:
    def __init__(self, config=None):
        pass

    def generate(self, messages, temperature=None, max_tokens=None):
        return LLMResponse(text="API mock answer", model="mock")


class TestFastAPIBackend:
    def test_health_endpoint(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "experiments_summary" in data

    def test_list_experiment_configs(self):
        resp = client.get("/experiments/configs")
        assert resp.status_code == 200
        configs = resp.json()
        assert len(configs) == 25

    def test_list_results_and_pareto(self):
        r1 = client.get("/experiments/results")
        r2 = client.get("/experiments/pareto")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert isinstance(r1.json(), list)
        assert isinstance(r2.json(), list)

    def test_ingest_and_query_flow(self):
        with (
            patch("src.rag.pipeline.Embedder", _APIMockEmbedder),
            patch("src.rag.pipeline.LLMClient", _APIMockLLM),
        ):
            ingest_resp = client.post(
                "/rag/ingest",
                json={
                    "documents": [
                        {"doc_id": "d1", "title": "RAG", "text": "Retrieval augmented generation improves factuality."}
                    ],
                    "chunk_size": 128,
                    "chunk_overlap": 20,
                },
            )
            assert ingest_resp.status_code == 200
            assert ingest_resp.json()["status"] == "indexed"

            query_resp = client.post(
                "/rag/query",
                json={"question": "What does RAG improve?", "top_k": 1, "generate_answer": True},
            )
            assert query_resp.status_code == 200
            q_data = query_resp.json()
            assert q_data["answer"] == "API mock answer"
            assert len(q_data["retrieved_chunks"]) == 1


class TestDashboardSmoke:
    def test_dashboard_files_exist_and_compile(self, project_root: Path):
        dashboard_files = [
            project_root / "dashboard/app.py",
            project_root / "dashboard/pages/1_Project_Overview.py",
            project_root / "dashboard/pages/2_RAG_Playground.py",
            project_root / "dashboard/pages/3_Experiment_Config.py",
            project_root / "dashboard/pages/4_Performance_Comparison.py",
            project_root / "dashboard/pages/5_Pareto_Frontier.py",
            project_root / "dashboard/pages/6_Experiment_Results.py",
            project_root / "dashboard/pages/7_Methodology.py",
        ]
        for p in dashboard_files:
            assert p.exists(), f"Missing dashboard file: {p}"
            spec = importlib.util.spec_from_file_location(p.stem, p)
            assert spec is not None
            # Compile check to catch syntax errors without launching Streamlit runtime
            compile(p.read_text(encoding="utf-8"), str(p), "exec")

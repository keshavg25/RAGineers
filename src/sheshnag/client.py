"""
Sheshnag Batch API client (https://sheshnag.dau.ac.in).

Implements the OpenAI-compatible asynchronous batch workflow:
1. ``POST /v1/files`` — upload JSONL prompt file
2. ``POST /v1/batches`` — submit batch job
3. ``GET /v1/batches/{batch_id}`` — poll status (validating, validated, in_progress, completed, failed)
4. ``GET /v1/files/{file_id}/content`` — download completed output JSONL
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx

from src.utils.logging_config import get_logger

logger = get_logger(__name__)

WAITING_STATES = {"validating", "validated", "in_progress", "finalizing"}


class SheshnagClient:
    """
    HTTP client for Sheshnag's OpenAI-compatible Batch API.
    """

    def __init__(
        self,
        base_url: str = "https://sheshnag.dau.ac.in/v1",
        api_key: str = "",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("Sheshnag API key is required (set RAG_SHESHNAG_API_KEY).")
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout

    def upload_file(self, jsonl_path: str | Path) -> str:
        """Upload a JSONL batch file and return its ``file_id``."""
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"Batch JSONL file not found: {path}")

        with httpx.Client(timeout=self.timeout) as client:
            with open(path, "rb") as f:
                resp = client.post(
                    f"{self.base_url}/files",
                    headers=self.headers,
                    files={"file": (path.name, f, "application/jsonl")},
                    data={"purpose": "batch"},
                )
            resp.raise_for_status()
            file_id = resp.json()["id"]
            logger.info("Uploaded %s to Sheshnag -> file_id=%s", path.name, file_id)
            return file_id

    def submit_batch(
        self,
        input_file_id: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Submit a batch job for *input_file_id*."""
        payload: dict[str, Any] = {
            "input_file_id": input_file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": completion_window,
        }
        if metadata:
            payload["metadata"] = metadata

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/batches",
                headers=self.headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            logger.info("Submitted Sheshnag batch %s (status=%s)", data.get("id"), data.get("status"))
            return data

    def get_batch_status(self, batch_id: str) -> dict[str, Any]:
        """Fetch current status of *batch_id*."""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/batches/{batch_id}",
                headers=self.headers,
            )
            resp.raise_for_status()
            return resp.json()

    def download_file(self, file_id: str, output_path: str | Path) -> Path:
        """Download output or error JSONL file from Sheshnag."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/files/{file_id}/content",
                headers=self.headers,
            )
            resp.raise_for_status()
            out.write_bytes(resp.content)
        logger.info("Downloaded Sheshnag file %s -> %s", file_id, out)
        return out

    def wait_for_completion(
        self,
        batch_id: str,
        poll_interval_s: float = 15.0,
        max_wait_s: float = 3600.0,
    ) -> dict[str, Any]:
        """Poll until batch reaches ``completed`` or a terminal error state."""
        deadline = time.monotonic() + max_wait_s
        while time.monotonic() < deadline:
            info = self.get_batch_status(batch_id)
            status = info.get("status", "")
            if status == "completed":
                return info
            if status in ("failed", "expired", "cancelled"):
                raise RuntimeError(f"Sheshnag batch {batch_id} ended with status={status}: {info}")
            time.sleep(poll_interval_s)
        raise TimeoutError(f"Sheshnag batch {batch_id} timed out after {max_wait_s}s.")

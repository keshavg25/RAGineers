"""Tests for Sheshnag batch JSONL builder, parser, and client."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.sheshnag.client import SheshnagClient
from src.sheshnag.job_builder import build_batch_line, write_batch_jsonl
from src.sheshnag.result_parser import parse_batch_output


class TestSheshnagIntegration:
    def test_build_and_write_batch_jsonl(self, tmp_dir: Path):
        items = [
            ("req-1", [{"role": "user", "content": "Hello"}]),
            ("req-2", [{"role": "user", "content": "World"}]),
        ]
        out = write_batch_jsonl(items, tmp_dir / "batch.jsonl", model="llama3-8b")
        assert out.exists()
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        parsed = json.loads(lines[0])
        assert parsed["custom_id"] == "req-1"
        assert parsed["url"] == "/v1/chat/completions"
        assert parsed["body"]["model"] == "llama3-8b"

    def test_parse_batch_output(self, tmp_dir: Path):
        out_path = tmp_dir / "output.jsonl"
        rows = [
            {
                "custom_id": "req-1",
                "response": {"body": {"choices": [{"message": {"content": "Answer one"}}]}},
            },
            {"custom_id": "req-2", "error": {"message": "timeout"}},
        ]
        out_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        parsed = parse_batch_output(out_path)
        assert parsed["req-1"].text == "Answer one"
        assert parsed["req-1"].error == ""
        assert parsed["req-2"].text == ""
        assert "timeout" in parsed["req-2"].error

    def test_client_requires_api_key(self):
        with pytest.raises(ValueError, match="API key"):
            SheshnagClient(api_key="")

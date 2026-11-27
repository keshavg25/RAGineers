"""
JSONL batch job builder for the Sheshnag OpenAI-compatible Batch API.

Prepares JSONL input files for:
1. Batch RAG answer generation (from locally retrieved contexts).
2. Batch LLM-as-Judge evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def build_batch_line(
    custom_id: str,
    messages: list[dict[str, str]],
    model: str = "meta-llama/Llama-3-8B-Instruct",
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> dict:
    """Create a single Sheshnag-compatible JSONL batch request object."""
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
    }


def write_batch_jsonl(
    items: Iterable[tuple[str, list[dict[str, str]]]],
    output_path: str | Path,
    model: str = "meta-llama/Llama-3-8B-Instruct",
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> Path:
    """
    Write ``(custom_id, messages)`` pairs to a JSONL file ready for ``POST /v1/files``.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for custom_id, messages in items:
            record = build_batch_line(
                custom_id=custom_id,
                messages=messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            f.write(json.dumps(record) + "\n")
    return out

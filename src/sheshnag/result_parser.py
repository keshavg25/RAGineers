"""
Parser for Sheshnag Batch API output JSONL files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BatchOutputItem:
    """Single parsed response from a Sheshnag output JSONL."""

    custom_id: str
    text: str
    error: str = ""


def parse_batch_output(jsonl_path: str | Path) -> dict[str, BatchOutputItem]:
    """
    Parse a Sheshnag batch output JSONL into ``{custom_id: BatchOutputItem}``.
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Batch output file not found: {path}")

    results: dict[str, BatchOutputItem] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            record = json.loads(raw)
            cid = str(record.get("custom_id", ""))
            err = record.get("error")
            if err:
                results[cid] = BatchOutputItem(custom_id=cid, text="", error=str(err))
                continue

            body = (record.get("response") or {}).get("body") or {}
            choices = body.get("choices") or []
            text = ""
            if choices:
                text = ((choices[0].get("message") or {}).get("content") or "").strip()
            results[cid] = BatchOutputItem(custom_id=cid, text=text)

    return results

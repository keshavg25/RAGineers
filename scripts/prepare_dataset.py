"""
Dataset preparation script — download and prepare SciFact via BEIR.

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --data-dir data/raw --dataset scifact

This script:
  1. Downloads the SciFact dataset from the BEIR repository.
  2. Extracts corpus, queries, and qrels into data/raw/scifact/.
  3. Validates file integrity and prints dataset statistics.
  4. Verifies ground-truth relevance judgments are loadable.

The downloaded files follow the BEIR standard format:
  - corpus.jsonl   (5,183 documents)
  - queries.jsonl  (300 test queries)
  - qrels/test.tsv (339 relevance judgments)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import click

from src.utils.logging_config import setup_logging, get_logger

logger = get_logger(__name__)

BEIR_DATASET_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
)


def _download_from_huggingface(dataset: str, dataset_dir: Path) -> None:
    """Fallback: download BEIR dataset from Hugging Face Hub and write JSONL/TSV."""
    import shutil
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo_id = f"BeIR/{dataset}"
    qrels_repo_id = f"BeIR/{dataset}-qrels"
    logger.info("Falling back to Hugging Face Hub (%s & %s) ...", repo_id, qrels_repo_id)

    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "qrels").mkdir(parents=True, exist_ok=True)

    corpus_pq = hf_hub_download(
        repo_id=repo_id,
        filename="corpus/corpus-00000-of-00001.parquet",
        repo_type="dataset",
    )
    queries_pq = hf_hub_download(
        repo_id=repo_id,
        filename="queries/queries-00000-of-00001.parquet",
        repo_type="dataset",
    )

    pd.read_parquet(corpus_pq).to_json(
        dataset_dir / "corpus.jsonl", orient="records", lines=True, force_ascii=False
    )
    pd.read_parquet(queries_pq).to_json(
        dataset_dir / "queries.jsonl", orient="records", lines=True, force_ascii=False
    )

    for split_file in ("test.tsv", "train.tsv"):
        try:
            tsv_path = hf_hub_download(
                repo_id=qrels_repo_id,
                filename=split_file,
                repo_type="dataset",
            )
            shutil.copyfile(tsv_path, dataset_dir / "qrels" / split_file)
        except Exception:
            pass


def download_and_extract(dataset: str, data_dir: Path) -> Path:
    """
    Download a BEIR dataset and extract it.

    Tries the official TU Darmstadt BEIR mirror first, and falls back to
    Hugging Face Hub (``BeIR/<dataset>``) if the mirror is unreachable.
    """
    import zipfile
    import httpx

    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = data_dir / dataset

    if dataset_dir.exists() and (dataset_dir / "corpus.jsonl").exists():
        logger.info("Dataset '%s' already exists at %s", dataset, dataset_dir)
        return dataset_dir

    url = BEIR_DATASET_URL.format(dataset=dataset)
    zip_path = data_dir / f"{dataset}.zip"

    try:
        logger.info("Downloading %s from %s ...", dataset, url)
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        logger.info("Download complete: %s (%.1f MB)", zip_path, zip_path.stat().st_size / 1e6)

        logger.info("Extracting to %s ...", data_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(str(data_dir))
        zip_path.unlink()
        logger.info("Extraction complete, zip removed.")
    except Exception as exc:
        logger.warning("Primary BEIR mirror failed (%s). Using Hugging Face fallback.", exc)
        if zip_path.exists():
            zip_path.unlink()
        _download_from_huggingface(dataset, dataset_dir)

    return dataset_dir


def load_corpus(path: Path) -> dict[str, dict]:
    """Load BEIR corpus.jsonl into {doc_id: {title, text}}."""
    corpus = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line.strip())
            corpus[doc["_id"]] = {
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
            }
    return corpus


def load_queries(path: Path) -> dict[str, str]:
    """Load BEIR queries.jsonl into {query_id: query_text}."""
    queries = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line.strip())
            queries[q["_id"]] = q["text"]
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """
    Load BEIR qrels TSV into {query_id: {doc_id: relevance}}.

    Handles both header-less and header-containing TSV files.
    """
    qrels: dict[str, dict[str, int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            # Skip header
            if i == 0 and parts[0] in ("query-id", "query_id", "qid"):
                continue
            if len(parts) < 3:
                logger.warning("Skipping malformed line %d: %s", i, line)
                continue
            qid, did, score = parts[0], parts[1], int(parts[2])
            if qid not in qrels:
                qrels[qid] = {}
            qrels[qid][did] = score
    return qrels


def validate_dataset(dataset_dir: Path) -> bool:
    """Validate that all required files exist and load correctly."""
    required_files = [
        "corpus.jsonl",
        "queries.jsonl",
    ]
    qrels_candidates = [
        "qrels/test.tsv",
        "qrels/dev.tsv",
    ]

    all_ok = True

    for f in required_files:
        path = dataset_dir / f
        if not path.exists():
            logger.error("Missing required file: %s", path)
            all_ok = False
        else:
            logger.info("✓ Found %s", path)

    qrels_found = False
    for f in qrels_candidates:
        path = dataset_dir / f
        if path.exists():
            logger.info("✓ Found %s", path)
            qrels_found = True

    if not qrels_found:
        logger.error("No qrels file found in %s", dataset_dir / "qrels")
        all_ok = False

    return all_ok


def print_dataset_stats(dataset_dir: Path) -> None:
    """Print summary statistics for the downloaded dataset."""
    corpus = load_corpus(dataset_dir / "corpus.jsonl")
    queries = load_queries(dataset_dir / "queries.jsonl")

    # Try test qrels first, fall back to dev
    qrels_path = dataset_dir / "qrels" / "test.tsv"
    if not qrels_path.exists():
        qrels_path = dataset_dir / "qrels" / "dev.tsv"
    qrels = load_qrels(qrels_path)

    # Compute stats
    doc_lengths = [len(d["text"].split()) for d in corpus.values()]
    avg_doc_len = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
    total_judgments = sum(len(docs) for docs in qrels.values())

    print("\n" + "=" * 60)
    print("  DATASET STATISTICS")
    print("=" * 60)
    print(f"  Documents:          {len(corpus):,}")
    print(f"  Queries:            {len(queries):,}")
    print(f"  Relevance pairs:    {total_judgments:,}")
    print(f"  Queries with rels:  {len(qrels):,}")
    print(f"  Avg doc length:     {avg_doc_len:.0f} words")
    print(f"  Min doc length:     {min(doc_lengths)} words")
    print(f"  Max doc length:     {max(doc_lengths)} words")
    print(f"  Avg rels/query:     {total_judgments / len(qrels):.1f}")
    print("=" * 60 + "\n")


@click.command()
@click.option(
    "--data-dir",
    type=click.Path(),
    default="data/raw",
    help="Directory to store downloaded datasets.",
)
@click.option(
    "--dataset",
    type=str,
    default="scifact",
    help="BEIR dataset name to download.",
)
def main(data_dir: str, dataset: str) -> None:
    """Download and prepare a BEIR dataset for RAG experiments."""
    setup_logging(level="INFO")

    data_path = PROJECT_ROOT / data_dir
    logger.info("Preparing dataset '%s' in %s", dataset, data_path)

    # Download
    dataset_dir = download_and_extract(dataset, data_path)

    # Validate
    if not validate_dataset(dataset_dir):
        logger.error("Dataset validation failed!")
        sys.exit(1)

    # Stats
    print_dataset_stats(dataset_dir)

    logger.info("Dataset '%s' is ready at %s", dataset, dataset_dir)


if __name__ == "__main__":
    main()

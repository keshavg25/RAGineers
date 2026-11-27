"""
CLI runner for RAG Quality-Efficiency Frontier experiments.

Examples:
    python scripts/run_experiments.py --config A1 --pilot
    python scripts/run_experiments.py --group A
    python scripts/run_experiments.py --all --resume
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import click

from src.config import SystemConfig
from src.experiments.batch_runner import BatchRunner
from src.experiments.config_generator import generate_experiment_configs
from src.experiments.result_store import ResultStore
from src.experiments.runner import ExperimentRunner
from src.ingestion.loader import load_beir_corpus, load_beir_qrels, load_beir_queries
from src.utils.logging_config import get_logger, setup_logging

logger = get_logger(__name__)


@click.command()
@click.option("--config", "config_id", type=str, default=None, help="Run a single config ID (e.g. A1).")
@click.option("--group", type=str, default=None, help="Run all configs in a group (A, B, C, D, E, F).")
@click.option("--all", "run_all", is_flag=True, help="Run all configured experiments.")
@click.option("--include-stretch/--no-stretch", default=False, help="Include Experiment F (scalability).")
@click.option("--pilot", is_flag=True, help="Fast pilot mode (50 queries).")
@click.option("--resume/--no-resume", default=True, help="Skip already completed experiments.")
@click.option("--with-llm", is_flag=True, help="Enable LLM answer generation and LLM-as-Judge.")
@click.option("--answer-limit", type=int, default=50, help="Max queries for LLM answer evaluation.")
@click.option("--dataset-dir", type=str, default="data/raw/scifact", help="Path to BEIR dataset directory.")
def main(
    config_id: str | None,
    group: str | None,
    run_all: bool,
    include_stretch: bool,
    pilot: bool,
    resume: bool,
    with_llm: bool,
    answer_limit: int,
    dataset_dir: str,
) -> None:
    """Execute controlled RAG experiments and store results in SQLite."""
    sys_cfg = SystemConfig()
    setup_logging(level=sys_cfg.log_level, log_file=sys_cfg.log_file, project_root=PROJECT_ROOT)

    groups = [group] if group else None
    configs = generate_experiment_configs(
        baseline_path=PROJECT_ROOT / "configs/baseline.yaml",
        experiments_path=PROJECT_ROOT / "configs/experiments.yaml",
        include_stretch=include_stretch or (group is not None and group.upper() == "F"),
        groups=groups,
    )

    if config_id:
        configs = [c for c in configs if c.experiment_id.upper() == config_id.upper()]
    elif not group and not run_all:
        raise click.UsageError("Specify --config <ID>, --group <LETTER>, or --all.")

    if not configs:
        raise click.ClickException("No matching experiment configurations found.")

    if pilot:
        for c in configs:
            c.num_queries = 50
            c.num_runs = 1
            c.warmup_runs = 0

    ds_path = PROJECT_ROOT / dataset_dir
    documents = load_beir_corpus(ds_path / "corpus.jsonl")
    queries = load_beir_queries(ds_path / "queries.jsonl")
    qrels_path = ds_path / "qrels" / "test.tsv"
    if not qrels_path.exists():
        qrels_path = ds_path / "qrels" / "dev.tsv"
    qrels = load_beir_qrels(qrels_path)

    # Filter queries to those that have qrels so evaluation is consistent
    queries_with_rels = [q for q in queries if q.query_id in qrels]
    logger.info("Using %d queries with ground-truth qrels", len(queries_with_rels))

    store = ResultStore(sys_cfg.db_full_path)
    runner = ExperimentRunner(
        index_dir=sys_cfg.index_path,
        evaluate_answers=with_llm,
        answer_eval_limit=answer_limit,
    )
    batch_runner = BatchRunner(runner=runner, store=store)
    results = batch_runner.run_batch(
        configs=configs,
        documents=documents,
        queries=queries_with_rels,
        qrels=qrels,
        resume=resume,
    )

    completed = sum(1 for r in results if r.get("status") == "completed")
    failed = sum(1 for r in results if r.get("status") == "failed")
    logger.info("Batch finished: %d completed, %d failed", completed, failed)


if __name__ == "__main__":
    main()

"""
Batch experiment orchestrator with resumption and error isolation.
"""

from __future__ import annotations

from typing import Any

from src.config import ExperimentConfig
from src.experiments.result_store import ResultStore
from src.experiments.runner import ExperimentRunner
from src.ingestion.loader import Document, Query
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class BatchRunner:
    """
    Executes a sequence of :class:`ExperimentConfig` runs and persists
    results to a :class:`ResultStore`.
    """

    def __init__(self, runner: ExperimentRunner, store: ResultStore) -> None:
        self.runner = runner
        self.store = store

    def run_batch(
        self,
        configs: list[ExperimentConfig],
        documents: list[Document],
        queries: list[Query],
        qrels: dict[str, dict[str, int]],
        dataset_id: str = "scifact",
        resume: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Run all *configs* in order.

        If *resume* is True, experiments already recorded with
        ``status == 'completed'`` in *store* are skipped.
        """
        results: list[dict[str, Any]] = []

        for idx, cfg in enumerate(configs, start=1):
            if resume:
                existing = self.store.get_result(cfg.experiment_id)
                if existing and existing.get("status") == "completed":
                    logger.info(
                        "[%d/%d] Skipping %s (already completed)",
                        idx,
                        len(configs),
                        cfg.experiment_id,
                    )
                    results.append(existing)
                    continue

            logger.info(
                "[%d/%d] Running experiment %s (%s)",
                idx,
                len(configs),
                cfg.experiment_id,
                cfg.experiment_name,
            )
            record = self.runner.run(
                config=cfg,
                documents=documents,
                queries=queries,
                qrels=qrels,
                dataset_id=dataset_id,
            )
            self.store.save_result(record)
            results.append(record)

        return results

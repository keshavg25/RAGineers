"""
Experiment matrix generator.

Reads ``configs/baseline.yaml`` and ``configs/experiments.yaml`` and
produces validated :class:`~src.config.ExperimentConfig` instances for
Experiments A–F.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from src.config import (
    ChunkingConfig,
    EmbeddingConfig,
    EmbeddingModelName,
    ExperimentConfig,
    IndexType,
    LLMBackend,
    LLMConfig,
    RetrievalConfig,
    VectorPrecision,
)


def load_yaml(path: str | Path) -> dict:
    """Load a YAML file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def generate_experiment_configs(
    baseline_path: str | Path = "configs/baseline.yaml",
    experiments_path: str | Path = "configs/experiments.yaml",
    include_stretch: bool = True,
    groups: Optional[list[str]] = None,
) -> list[ExperimentConfig]:
    """
    Build all :class:`ExperimentConfig` objects defined in *experiments_path*,
    inheriting defaults from *baseline_path*.
    """
    base_raw = load_yaml(baseline_path).get("baseline", {})
    exp_raw = load_yaml(experiments_path)

    base_chunk = base_raw.get("chunking", {})
    base_emb = base_raw.get("embedding", {})
    base_ret = base_raw.get("retrieval", {})
    base_llm = base_raw.get("llm", {})
    base_exp = base_raw.get("experiment", {})

    configs: list[ExperimentConfig] = []

    for section_key, section in exp_raw.items():
        if not isinstance(section, dict) or "configs" not in section:
            continue
        group = str(section.get("group", "")).upper()
        if groups and group not in [g.upper() for g in groups]:
            continue
        if not include_stretch and section.get("stretch_goal", False):
            continue

        for item in section["configs"]:
            chunk_cfg = ChunkingConfig(
                chunk_size=item.get("chunk_size", base_chunk.get("chunk_size", 256)),
                chunk_overlap=item.get("chunk_overlap", base_chunk.get("chunk_overlap", 50)),
                tokenizer=base_chunk.get("tokenizer", "cl100k_base"),
            )
            emb_cfg = EmbeddingConfig(
                model_name=EmbeddingModelName(
                    item.get("embedding_model", base_emb.get("model_name", "BAAI/bge-base-en-v1.5"))
                ),
                dimension=item.get("dimension", base_emb.get("dimension")),
                batch_size=base_emb.get("batch_size", 64),
                normalize=base_emb.get("normalize", True),
                device=base_emb.get("device", "auto"),
            )
            ret_cfg = RetrievalConfig(
                index_type=IndexType(item.get("index_type", base_ret.get("index_type", "Flat"))),
                vector_precision=VectorPrecision(
                    item.get("vector_precision", base_ret.get("vector_precision", "float32"))
                ),
                top_k=item.get("top_k", base_ret.get("top_k", 5)),
                nprobe=base_ret.get("nprobe", 16),
                hnsw_ef_search=base_ret.get("hnsw_ef_search", 64),
                hnsw_ef_construction=base_ret.get("hnsw_ef_construction", 200),
            )
            llm_cfg = LLMConfig(
                backend=LLMBackend(base_llm.get("backend", "ollama")),
                model=base_llm.get("model", "llama3.1:8b"),
                temperature=base_llm.get("temperature", 0.0),
                max_tokens=base_llm.get("max_tokens", 512),
                seed=base_llm.get("seed", 42),
                base_url=base_llm.get("base_url", "http://localhost:11434/v1"),
            )

            configs.append(
                ExperimentConfig(
                    experiment_id=item["id"],
                    experiment_name=item["name"],
                    experiment_group=group,
                    description=section.get("name", ""),
                    chunking=chunk_cfg,
                    embedding=emb_cfg,
                    retrieval=ret_cfg,
                    llm=llm_cfg,
                    num_queries=base_exp.get("num_queries"),
                    corpus_multiplier=item.get("corpus_multiplier", 1),
                    num_runs=base_exp.get("num_runs", 3),
                    warmup_runs=base_exp.get("warmup_runs", 1),
                    random_seed=base_exp.get("random_seed", 42),
                )
            )

    return configs

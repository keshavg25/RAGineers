"""
Pareto frontier and diminishing-returns analysis for RAG configurations.

A configuration ``p`` is Pareto-dominated if there exists another
configuration ``q`` that is at least as good on every objective and
strictly better on at least one objective.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def compute_pareto_mask(
    df: pd.DataFrame,
    objectives: list[tuple[str, str]],
) -> pd.Series:
    """
    Identify Pareto-optimal rows in *df* for an arbitrary list of objectives.

    Parameters
    ----------
    df : pd.DataFrame
        Experiment results table.
    objectives : list of (column_name, direction)
        ``direction`` must be ``'max'`` or ``'min'``.
    """
    if df.empty:
        return pd.Series([], dtype=bool, index=df.index)

    cols = [col for col, _ in objectives]
    valid_mask = df[cols].notna().all(axis=1)
    is_pareto = pd.Series(False, index=df.index)

    valid_df = df.loc[valid_mask, cols]
    if valid_df.empty:
        return is_pareto

    # Convert all objectives to "higher is better"
    matrix = np.zeros((len(valid_df), len(objectives)), dtype=np.float64)
    for j, (col, direction) in enumerate(objectives):
        vals = valid_df[col].to_numpy(dtype=np.float64)
        matrix[:, j] = vals if direction == "max" else -vals

    n = len(matrix)
    pareto_flags = np.ones(n, dtype=bool)
    for i in range(n):
        if not pareto_flags[i]:
            continue
        # j dominates i iff all(matrix[j] >= matrix[i]) and any(matrix[j] > matrix[i])
        ge = np.all(matrix >= matrix[i], axis=1)
        gt = np.any(matrix > matrix[i], axis=1)
        if np.any(ge & gt):
            pareto_flags[i] = False

    is_pareto.loc[valid_df.index] = pareto_flags
    return is_pareto


def get_pareto_frontier_2d(
    df: pd.DataFrame,
    cost_col: str,
    quality_col: str,
    minimize_cost: bool = True,
    maximize_quality: bool = True,
) -> pd.DataFrame:
    """
    Return the 2D Pareto-optimal rows sorted by *cost_col*.
    """
    cost_dir = "min" if minimize_cost else "max"
    qual_dir = "max" if maximize_quality else "min"
    mask = compute_pareto_mask(df, [(cost_col, cost_dir), (quality_col, qual_dir)])
    frontier = df.loc[mask].copy()
    return frontier.sort_values(by=cost_col, ascending=minimize_cost)


def best_under_constraint(
    df: pd.DataFrame,
    quality_col: str,
    constraint_col: str,
    max_constraint: float,
) -> Optional[pd.Series]:
    """
    Return the highest-quality configuration satisfying
    ``df[constraint_col] <= max_constraint``.
    """
    eligible = df.dropna(subset=[quality_col, constraint_col])
    eligible = eligible[eligible[constraint_col] <= max_constraint]
    if eligible.empty:
        return None
    best_idx = eligible[quality_col].idxmax()
    return eligible.loc[best_idx]


def compute_diminishing_returns(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> pd.DataFrame:
    """
    Compute marginal gain ``dy / dx`` along a sorted parameter axis (e.g. Top-K).
    """
    sub = df.dropna(subset=[x_col, y_col]).sort_values(by=x_col).copy()
    if sub.empty:
        return sub
    sub["delta_x"] = sub[x_col].diff()
    sub["delta_y"] = sub[y_col].diff()
    sub["marginal_gain_per_unit"] = np.where(
        sub["delta_x"] > 0, sub["delta_y"] / sub["delta_x"], np.nan
    )
    return sub

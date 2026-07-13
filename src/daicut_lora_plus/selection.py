from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from .scores import FEATURE_COLUMNS, score_components


def select_best_candidates(
    frame: pd.DataFrame,
    group_column: str = "theme",
    weights: Mapping[str, float] | None = None,
    score_column: str = "selection_score",
    top_k: int = 1,
) -> pd.DataFrame:
    """Rank candidates within each theme/group and return the top-k rows."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    missing = [c for c in [group_column, *FEATURE_COLUMNS] if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    result = frame.copy()
    result[score_column] = [
        score_components(row, weights) for row in result[FEATURE_COLUMNS].to_dict(orient="records")
    ]
    result = result.sort_values([group_column, score_column], ascending=[True, False])
    result["rank_within_group"] = result.groupby(group_column).cumcount() + 1
    return result[result["rank_within_group"] <= top_k].reset_index(drop=True)


def rank_all_candidates(
    frame: pd.DataFrame,
    group_column: str = "theme",
    weights: Mapping[str, float] | None = None,
    score_column: str = "selection_score",
) -> pd.DataFrame:
    result = frame.copy()
    result[score_column] = [
        score_components(row, weights) for row in result[FEATURE_COLUMNS].to_dict(orient="records")
    ]
    result = result.sort_values([group_column, score_column], ascending=[True, False])
    result["rank_within_group"] = result.groupby(group_column).cumcount() + 1
    return result.reset_index(drop=True)

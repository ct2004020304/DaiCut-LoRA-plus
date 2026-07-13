from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon

RATING_COLUMNS = [
    "style_consistency",
    "subject_clarity",
    "paper_cut_feeling",
    "structural_integrity",
    "overall_aesthetic",
]

PRIVATE_COLUMNS = ["user_agent", "ip_hash", "comments"]


def sanitize_human_evaluation(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove fields that should not be published in a research repository."""
    return frame.drop(columns=[c for c in PRIVATE_COLUMNS if c in frame.columns], errors="ignore").copy()


def aggregate_image_scores(
    frame: pd.DataFrame,
    image_column: str = "image_id",
    rating_columns: Iterable[str] = RATING_COLUMNS,
) -> pd.DataFrame:
    rating_columns = list(rating_columns)
    work = frame.copy()
    if "average_score" not in work.columns:
        work["average_score"] = work[rating_columns].mean(axis=1)
    metadata = [c for c in [image_column, "theme", "theme_cn", "anonymous_group"] if c in work.columns]
    grouped = work.groupby(metadata, dropna=False)
    agg = grouped[[*rating_columns, "average_score"]].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def paired_method_comparison(
    frame: pd.DataFrame,
    method_column: str,
    subject_column: str = "submission_id",
    value_column: str = "average_score",
    method_a: str = "DCS",
    method_b: str = "Random",
) -> dict[str, float | int | str]:
    pivot = frame.pivot_table(
        index=subject_column,
        columns=method_column,
        values=value_column,
        aggfunc="mean",
    )
    pivot = pivot.dropna(subset=[method_a, method_b])
    a = pivot[method_a].to_numpy(dtype=float)
    b = pivot[method_b].to_numpy(dtype=float)
    if len(a) < 2:
        raise ValueError("At least two paired observations are required.")
    t_result = ttest_rel(a, b)
    try:
        w_result = wilcoxon(a, b)
        wilcoxon_p = float(w_result.pvalue)
    except ValueError:
        wilcoxon_p = float("nan")
    diff = a - b
    effect = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
    return {
        "method_a": method_a,
        "method_b": method_b,
        "n_pairs": int(len(a)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_difference": float(diff.mean()),
        "paired_t": float(t_result.statistic),
        "paired_t_p": float(t_result.pvalue),
        "wilcoxon_p": wilcoxon_p,
        "cohens_dz": effect,
    }


def correlation_report(
    frame: pd.DataFrame,
    prediction_columns: Iterable[str],
    target_column: str = "average_score",
) -> pd.DataFrame:
    target = frame[target_column].to_numpy(dtype=float)
    rows = []
    for column in prediction_columns:
        pred = frame[column].to_numpy(dtype=float)
        rows.append(
            {
                "method": column,
                "pearson": float(pearsonr(pred, target).statistic),
                "spearman": float(spearmanr(pred, target).statistic),
                "n": int(len(frame)),
            }
        )
    return pd.DataFrame(rows)

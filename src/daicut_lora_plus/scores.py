from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "foreground_score",
    "background_score",
    "edge_score",
    "skeleton_score",
    "connectivity_score",
    "symmetry_score",
]

DEFAULT_FIXED_WEIGHTS = {
    "foreground_score": 0.15,
    "background_score": 0.15,
    "edge_score": 0.15,
    "skeleton_score": 0.10,
    "connectivity_score": 0.20,
    "symmetry_score": 0.25,
}

DEFAULT_NORMALIZATION = {
    "foreground_target": 0.72,
    "foreground_tolerance": 0.30,
    "edge_target": 0.11,
    "edge_tolerance": 0.12,
    "skeleton_target": 0.045,
    "skeleton_tolerance": 0.060,
    "component_penalty": 0.20,
}


def triangular_appropriateness(value: float, target: float, tolerance: float) -> float:
    """Piecewise-linear appropriateness score clipped to [0, 1]."""
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    return float(np.clip(1.0 - abs(float(value) - target) / tolerance, 0.0, 1.0))


def normalize_structural_features(
    metrics: Mapping[str, float | int],
    params: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """
    Convert raw structural metrics into the six normalized DaiCut-Score components.

    These defaults reproduce the score transformation used for the reported experiments:
      SF = 1 - |foreground_ratio - 0.72| / 0.30
      SB = background_cleanliness
      SE = 1 - |edge_density - 0.11| / 0.12
      SK = 1 - |skeleton_length_ratio - 0.045| / 0.060
      SC = largest_component_ratio * exp[-0.20(component_count - 1)]
      SS = symmetry_score
    All components are clipped to [0, 1].
    """
    cfg = {**DEFAULT_NORMALIZATION, **(dict(params) if params else {})}
    component_count = max(0, int(metrics["component_count"]))
    connectivity = float(metrics["largest_component_ratio"]) * np.exp(
        -cfg["component_penalty"] * max(0, component_count - 1)
    )

    scores = {
        "foreground_score": triangular_appropriateness(
            metrics["foreground_ratio"], cfg["foreground_target"], cfg["foreground_tolerance"]
        ),
        "background_score": float(np.clip(metrics["background_cleanliness"], 0.0, 1.0)),
        "edge_score": triangular_appropriateness(
            metrics["edge_density"], cfg["edge_target"], cfg["edge_tolerance"]
        ),
        "skeleton_score": triangular_appropriateness(
            metrics["skeleton_length_ratio"], cfg["skeleton_target"], cfg["skeleton_tolerance"]
        ),
        "connectivity_score": float(np.clip(connectivity, 0.0, 1.0)),
        "symmetry_score": float(np.clip(metrics["symmetry_score"], 0.0, 1.0)),
    }
    return scores


def validate_weights(weights: Mapping[str, float], tolerance: float = 1e-8) -> dict[str, float]:
    missing = [name for name in FEATURE_COLUMNS if name not in weights]
    if missing:
        raise ValueError(f"Missing weights: {missing}")
    clean = {name: float(weights[name]) for name in FEATURE_COLUMNS}
    if any(value < 0 for value in clean.values()):
        raise ValueError("Weights must be non-negative.")
    total = sum(clean.values())
    if not np.isclose(total, 1.0, atol=tolerance):
        raise ValueError(f"Weights must sum to 1.0, received {total:.10f}.")
    return clean


def score_components(
    components: Mapping[str, float],
    weights: Mapping[str, float] | None = None,
) -> float:
    w = validate_weights(weights or DEFAULT_FIXED_WEIGHTS)
    return float(sum(float(components[name]) * w[name] for name in FEATURE_COLUMNS))


def compute_daicut_score(
    metrics: Mapping[str, float | int],
    weights: Mapping[str, float] | None = None,
    normalization_params: Mapping[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    components = normalize_structural_features(metrics, normalization_params)
    return score_components(components, weights), components


def add_daicut_scores(
    frame: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    normalization_params: Mapping[str, float] | None = None,
    score_column: str = "DaiCut_Score",
) -> pd.DataFrame:
    rows = []
    for _, row in frame.iterrows():
        score, components = compute_daicut_score(row.to_dict(), weights, normalization_params)
        rows.append({**row.to_dict(), **components, score_column: score})
    return pd.DataFrame(rows)

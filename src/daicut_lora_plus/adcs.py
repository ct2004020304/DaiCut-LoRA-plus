from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from .scores import FEATURE_COLUMNS

Objective = Literal["pearson", "spearman"]


@dataclass(frozen=True)
class ADCSResult:
    objective: Objective
    correlation: float
    weights: dict[str, float]
    combinations_evaluated: int
    step: float

    def as_dict(self) -> dict[str, float | str | int]:
        return {
            "objective": self.objective,
            "correlation": self.correlation,
            "combinations_evaluated": self.combinations_evaluated,
            "step": self.step,
            **{f"w_{k}": v for k, v in self.weights.items()},
        }


def correlation_score(prediction: np.ndarray, target: np.ndarray, objective: Objective) -> float:
    prediction = np.asarray(prediction, dtype=float)
    target = np.asarray(target, dtype=float)
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    if prediction.size < 3 or np.std(prediction) == 0 or np.std(target) == 0:
        return float("-inf")
    if objective == "pearson":
        return float(pearsonr(prediction, target).statistic)
    if objective == "spearman":
        return float(spearmanr(prediction, target).statistic)
    raise ValueError(f"Unknown objective: {objective}")


def simplex_weight_vectors(dimension: int, step: float):
    """Yield non-negative vectors whose entries sum to one at the requested grid step."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    units_float = 1.0 / float(step)
    units = int(round(units_float))
    if not np.isclose(units * step, 1.0, atol=1e-9):
        raise ValueError("step must divide 1.0 exactly, e.g. 0.1, 0.05 or 0.02")
    for multiset in combinations_with_replacement(range(dimension), units):
        counts = np.bincount(multiset, minlength=dimension).astype(float)
        yield counts / units


def score_with_weights(features: np.ndarray | pd.DataFrame, weights: dict[str, float] | np.ndarray) -> np.ndarray:
    if isinstance(features, pd.DataFrame):
        matrix = features[FEATURE_COLUMNS].to_numpy(dtype=float)
    else:
        matrix = np.asarray(features, dtype=float)
    if isinstance(weights, dict):
        vector = np.asarray([weights[name] for name in FEATURE_COLUMNS], dtype=float)
    else:
        vector = np.asarray(weights, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != vector.size:
        raise ValueError("Feature matrix and weight vector dimensions are incompatible.")
    return matrix @ vector


def fit_adcs_grid_search(
    features: pd.DataFrame | np.ndarray,
    human_scores: pd.Series | np.ndarray,
    objective: Objective = "pearson",
    step: float = 0.05,
    feature_columns: list[str] | None = None,
) -> ADCSResult:
    feature_columns = feature_columns or FEATURE_COLUMNS
    if isinstance(features, pd.DataFrame):
        matrix = features[feature_columns].to_numpy(dtype=float)
    else:
        matrix = np.asarray(features, dtype=float)
    target = np.asarray(human_scores, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("features must be a 2-D matrix")
    if matrix.shape[0] != target.shape[0]:
        raise ValueError("features and human_scores must have the same number of rows")

    # The complete step-0.05 simplex contains 53,130 vectors in six dimensions.
    # Evaluating them as one matrix is substantially faster than calling scipy once per vector.
    weight_matrix = np.asarray(list(simplex_weight_vectors(matrix.shape[1], step)), dtype=float)
    predictions = matrix @ weight_matrix.T  # shape: n_images x n_weight_vectors

    if objective == "spearman":
        predictions = rankdata(predictions, axis=0)
        target_work = rankdata(target)
    elif objective == "pearson":
        target_work = target
    else:
        raise ValueError(f"Unknown objective: {objective}")

    pred_centered = predictions - predictions.mean(axis=0, keepdims=True)
    target_centered = target_work - target_work.mean()
    numerator = target_centered @ pred_centered
    denominator = np.sqrt(np.sum(target_centered ** 2) * np.sum(pred_centered ** 2, axis=0))
    correlations = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, -np.inf, dtype=float),
        where=denominator > 0,
    )
    best_index = int(np.argmax(correlations))
    best_corr = float(correlations[best_index])
    best_weights = weight_matrix[best_index]

    return ADCSResult(
        objective=objective,
        correlation=best_corr,
        weights={name: float(value) for name, value in zip(feature_columns, best_weights)},
        combinations_evaluated=int(weight_matrix.shape[0]),
        step=step,
    )


def leave_one_out_predictions(
    frame: pd.DataFrame,
    target_column: str = "average_score",
    objective: Objective = "pearson",
    step: float = 0.05,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Optional robustness check that avoids fitting and scoring on the same image."""
    feature_columns = feature_columns or FEATURE_COLUMNS
    output = []
    for held_out in range(len(frame)):
        train = frame.drop(frame.index[held_out])
        test = frame.iloc[[held_out]]
        result = fit_adcs_grid_search(
            train[feature_columns], train[target_column], objective, step, feature_columns
        )
        prediction = score_with_weights(test[feature_columns], result.weights)[0]
        output.append(
            {
                "held_out_index": int(held_out),
                "target": float(test[target_column].iloc[0]),
                "prediction": float(prediction),
                **result.as_dict(),
            }
        )
    return pd.DataFrame(output)


def ablation_grid_search(
    frame: pd.DataFrame,
    target_column: str = "average_score",
    objective: Objective = "pearson",
    step: float = 0.05,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    feature_columns = feature_columns or FEATURE_COLUMNS
    rows = []
    full = fit_adcs_grid_search(frame[feature_columns], frame[target_column], objective, step, feature_columns)
    rows.append({"model": "Full ADCS", "dropped_feature": "", **full.as_dict()})
    for dropped in feature_columns:
        retained = [name for name in feature_columns if name != dropped]
        result = fit_adcs_grid_search(frame[retained], frame[target_column], objective, step, retained)
        weights = {name: 0.0 for name in feature_columns}
        weights.update(result.weights)
        rows.append(
            {
                "model": f"w/o {dropped}",
                "dropped_feature": dropped,
                "objective": result.objective,
                "correlation": result.correlation,
                "combinations_evaluated": result.combinations_evaluated,
                "step": result.step,
                **{f"w_{name}": weights[name] for name in feature_columns},
            }
        )
    return pd.DataFrame(rows)

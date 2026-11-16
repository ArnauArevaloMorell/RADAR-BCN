"""Train interpretable non-negative index weights from historical neighbourhood outcomes.

The model is a regularised logistic regression with weights constrained to the
probability simplex. This keeps every learned weight >= 0 and the weights sum to
1, so they can be read as relative contributions to the risk score.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


DEFAULT_ALPHA = 0.05


def project_simplex(values: np.ndarray) -> np.ndarray:
    """Project a vector onto {w: w >= 0, sum(w) = 1}."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not len(v):
        raise ValueError("values must be a non-empty one-dimensional array")
    ordered = np.sort(v)[::-1]
    cssv = np.cumsum(ordered) - 1.0
    candidates = np.flatnonzero(ordered - cssv / np.arange(1, len(v) + 1) > 0)
    if not len(candidates):
        return np.full(len(v), 1.0 / len(v))
    rho = candidates[-1]
    theta = cssv[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable logistic transform."""
    x = np.clip(np.asarray(values, dtype=float), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


def _binary_log_loss(y: np.ndarray, logits: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))


def fit_simplex_logistic(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    alpha: float = DEFAULT_ALPHA,
    max_iter: int = 20_000,
    tol: float = 1e-9,
) -> dict:
    """Fit a binary risk model with non-negative weights that sum to one.

    Missing feature values are expected to have been imputed to the training
    median (zero for robust-z components) by the caller. The intercept is free;
    only the component weights are constrained and regularised.
    """
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if features.empty or features.shape[1] == 0:
        raise ValueError("at least one feature is required")
    if not features.index.equals(target.index):
        raise ValueError("features and target must have the same index")
    if features.isna().any().any() or target.isna().any():
        raise ValueError("training data must be finite; impute/drop missing rows first")

    x = features.to_numpy(dtype=float)
    y = target.to_numpy(dtype=float)
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("target must contain only binary 0/1 labels")
    if len(np.unique(y)) < 2:
        raise ValueError("training target must contain both classes")

    n, p = x.shape
    means = x.mean(axis=0)
    xc = x - means
    weights = np.full(p, 1.0 / p)
    prevalence = float(y.mean())
    intercept = float(np.log(prevalence / (1.0 - prevalence)))

    design = np.column_stack([np.ones(n), xc])
    spectral_norm = float(np.linalg.norm(design, ord=2))
    step = 1.0 / (0.25 * spectral_norm * spectral_norm / n + alpha + 1e-12)
    converged = False

    for iteration in range(1, max_iter + 1):
        logits = intercept + xc @ weights
        residual = _sigmoid(logits) - y
        grad_intercept = float(residual.mean())
        grad_weights = xc.T @ residual / n + alpha * weights

        new_intercept = intercept - step * grad_intercept
        new_weights = project_simplex(weights - step * grad_weights)
        delta = max(abs(new_intercept - intercept), float(np.max(np.abs(new_weights - weights))))
        intercept, weights = new_intercept, new_weights
        if delta < tol:
            converged = True
            break

    logits = intercept + xc @ weights
    return {
        "feature_names": list(features.columns),
        "weights": {name: float(value) for name, value in zip(features.columns, weights)},
        "intercept": float(intercept),
        "feature_means": {name: float(value) for name, value in zip(features.columns, means)},
        "alpha": float(alpha),
        "iterations": int(iteration),
        "converged": bool(converged),
        "training_rows": int(n),
        "training_positives": int(y.sum()),
        "training_prevalence": prevalence,
        "training_log_loss": _binary_log_loss(y, logits),
        "training_objective": (_binary_log_loss(y, logits)
                               + 0.5 * alpha * float(np.dot(weights, weights))),
    }


def predict_probability(model: Mapping, features: pd.DataFrame) -> pd.Series:
    """Apply a fitted model; absent feature values use the fitted training median (robust z = 0)."""
    names: Sequence[str] = model["feature_names"]
    x = features.reindex(columns=names).fillna(0.0).to_numpy(dtype=float)
    means = np.asarray([model["feature_means"][name] for name in names], dtype=float)
    weights = np.asarray([model["weights"][name] for name in names], dtype=float)
    probability = _sigmoid(float(model["intercept"]) + (x - means) @ weights)
    return pd.Series(probability, index=features.index, name="predicted_risk")

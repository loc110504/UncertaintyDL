from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def error_detection_metrics(correct: np.ndarray, uncertainty: np.ndarray) -> dict[str, float]:
    correct = np.asarray(correct, dtype=np.int64)
    uncertainty = np.asarray(uncertainty, dtype=np.float32)
    error = 1 - correct

    if error.min() == error.max():
        return {"error_auroc": float("nan"), "error_aupr": float("nan")}

    return {
        "error_auroc": float(roc_auc_score(error, uncertainty)),
        "error_aupr": float(average_precision_score(error, uncertainty)),
    }


def risk_coverage_curve(correct: np.ndarray, uncertainty: np.ndarray) -> dict[str, np.ndarray | float]:
    correct = np.asarray(correct, dtype=np.float32)
    uncertainty = np.asarray(uncertainty, dtype=np.float32)
    order = np.argsort(uncertainty)
    accepted = correct[order]
    coverage = np.arange(1, accepted.shape[0] + 1, dtype=np.float32) / max(accepted.shape[0], 1)
    accuracy = np.cumsum(accepted) / np.arange(1, accepted.shape[0] + 1, dtype=np.float32)
    risk = 1.0 - accuracy
    return {
        "coverage": coverage,
        "risk": risk,
        "aurc": float(risk.mean()) if risk.size else 0.0,
    }


def safe_pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if x.size == 0 or y.size == 0:
        return float("nan")
    if np.isclose(x.std(), 0.0) or np.isclose(y.std(), 0.0):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

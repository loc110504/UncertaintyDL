from __future__ import annotations

import numpy as np


def per_sample_nll(prob: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    indices = np.arange(labels.shape[0])
    return -np.log(prob[indices, labels] + eps)


def mean_nll(prob: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    return float(per_sample_nll(prob=prob, labels=labels, eps=eps).mean())


def per_sample_brier(prob: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    onehot = np.eye(num_classes, dtype=np.float32)[labels]
    return ((prob - onehot) ** 2).sum(axis=1)


def mean_brier(prob: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    return float(per_sample_brier(prob=prob, labels=labels, num_classes=num_classes).mean())


def expected_calibration_error(
    confidence: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
) -> float:
    confidence = np.asarray(confidence, dtype=np.float32)
    correct = np.asarray(correct, dtype=np.float32)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for start, end in zip(bin_edges[:-1], bin_edges[1:], strict=False):
        mask = (confidence > start) & (confidence <= end)
        if start == 0.0:
            mask = (confidence >= start) & (confidence <= end)
        if not np.any(mask):
            continue
        acc = correct[mask].mean()
        conf = confidence[mask].mean()
        ece += float(mask.mean()) * abs(float(acc - conf))
    return float(ece)

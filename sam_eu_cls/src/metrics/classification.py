from __future__ import annotations

import numpy as np


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_classification_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    num_classes: int,
) -> dict[str, object]:
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for label, pred in zip(labels, preds, strict=False):
        confusion[label, pred] += 1

    accuracy = float((labels == preds).mean()) if labels.size else 0.0
    recalls = []
    f1s = []
    for cls_idx in range(num_classes):
        tp = confusion[cls_idx, cls_idx]
        fp = confusion[:, cls_idx].sum() - tp
        fn = confusion[cls_idx, :].sum() - tp
        recalls.append(_safe_divide(float(tp), float(tp + fn)))
        precision = _safe_divide(float(tp), float(tp + fp))
        recall = recalls[-1]
        f1s.append(_safe_divide(2.0 * precision * recall, precision + recall))

    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "confusion_matrix": confusion.tolist(),
    }

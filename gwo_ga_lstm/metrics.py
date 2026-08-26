"""Metrics for binary normal-versus-DDoS detection."""

from __future__ import annotations

import numpy as np


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    actual = np.asarray(y_true).astype(np.int64).ravel()
    predicted = np.asarray(y_pred).astype(np.int64).ravel()
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("binary labels must contain only 0 and 1")
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tp = int(((actual == 1) & (predicted == 1)).sum())
    return tn, fp, fn, tp


def _safe(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Return accuracy, precision, recall, F1, FPR, and confusion counts."""

    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    accuracy = _safe(tp + tn, tp + tn + fp + fn)
    precision = _safe(tp, tp + fp)
    recall = _safe(tp, tp + fn)
    f1 = _safe(2 * precision * recall, precision + recall)
    fpr = _safe(fp, fp + tn)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }

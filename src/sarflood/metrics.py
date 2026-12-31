"""Scores for the water class, from pooled confusion counts.

Pooling: add up TP, FP, FN and TN over all chips of an event first, then compute the score.
Averaging per-chip IoU instead would be undefined on the chips that contain no water.
"""

from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    """Counts for boolean water maps, over valid pixels only."""
    p, t = pred[valid].astype(bool), truth[valid].astype(bool)
    return {
        "tp": int((p & t).sum()),
        "fp": int((p & ~t).sum()),
        "fn": int((~p & t).sum()),
        "tn": int((~p & ~t).sum()),
    }


def scores(tp: float, fp: float, fn: float, tn: float = 0.0) -> dict[str, float]:
    """IoU, F1, precision and recall of the water class (NaN where undefined)."""

    def ratio(a: float, b: float) -> float:
        return float(a / b) if b > 0 else float("nan")

    return {
        "iou": ratio(tp, tp + fp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
    }

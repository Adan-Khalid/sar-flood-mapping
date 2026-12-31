"""Classic water thresholds for radar backscatter in dB: Otsu, and one threshold tuned on labels.

Everything works on histograms with fixed 0.1 dB bins from -50 to +10 dB. A threshold is always
a bin edge, so "pixel is water if value < threshold" can be counted exactly from a histogram.
Values outside the range are clipped into the end bins (a handful of pixels in Sen1Floods11).
"""

from __future__ import annotations

import numpy as np

DB_MIN, DB_MAX, BIN_DB = -50.0, 10.0, 0.1
EDGES = np.round(np.arange(DB_MIN, DB_MAX + BIN_DB / 2, BIN_DB), 6)


def histogram_db(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Counts (or summed weights) of finite dB values on the fixed bin grid."""
    values = np.asarray(values, dtype=np.float64)
    keep = np.isfinite(values)
    clipped = np.clip(values[keep], DB_MIN, DB_MAX - BIN_DB / 2)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)[keep]
    counts, _ = np.histogram(clipped, bins=EDGES, weights=w)
    return counts


def otsu_from_histogram(counts: np.ndarray, edges: np.ndarray = EDGES) -> float:
    """Otsu (1979): the edge that maximises the between-class variance.

    Class 0 is every bin left of the edge (darker: water), class 1 the rest. With class shares
    w0, w1 and class means m0, m1, the between-class variance is w0 * w1 * (m0 - m1)^2,
    written here as (mT * w0 - mu)^2 / (w0 * (1 - w0)) with mu the cumulative first moment.
    Returns NaN if the histogram has fewer than two non-empty bins.
    """
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0 or np.count_nonzero(counts) < 2:
        return float("nan")
    centres = (edges[:-1] + edges[1:]) / 2
    p = counts / total
    w0 = np.cumsum(p)[:-1]  # share left of edge k+1
    mu = np.cumsum(p * centres)[:-1]
    m_total = (p * centres).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m_total * w0 - mu) ** 2 / (w0 * (1.0 - w0))
    between[(w0 <= 0) | (w0 >= 1)] = -np.inf
    k = int(np.argmax(between))  # first maximum
    return float(edges[k + 1])


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu threshold of raw dB values (NaN ignored), on the fixed 0.1 dB grid."""
    return otsu_from_histogram(histogram_db(values))


def counts_below(hist: np.ndarray, threshold: float) -> float:
    """How many values (or how much weight) fall below a threshold that sits on a bin edge."""
    if not np.isfinite(threshold):
        return 0.0
    k = int(round((threshold - DB_MIN) / BIN_DB))
    k = min(max(k, 0), len(hist))
    return float(np.asarray(hist)[:k].sum())


def best_threshold(water_hist: np.ndarray, dry_hist: np.ndarray) -> tuple[float, float]:
    """Edge that gives the highest water IoU on labelled data; returns (threshold, IoU).

    For an edge, TP = water below it, FP = dry below it, FN = water above it, and
    IoU = TP / (TP + FP + FN) = TP / (all water + FP).
    """
    tp = np.concatenate([[0.0], np.cumsum(water_hist)])
    fp = np.concatenate([[0.0], np.cumsum(dry_hist)])
    water_total = tp[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(water_total + fp > 0, tp / (water_total + fp), 0.0)
    k = int(np.argmax(iou))
    return float(EDGES[k]), float(iou[k])

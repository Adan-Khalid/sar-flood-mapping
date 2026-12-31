"""Lee speckle filter (Lee 1980), written to match ESA SNAP's "Lee" filter.

Speckle is multiplicative: observed intensity z = x * v, with v a random factor of mean 1 and
variance Cu^2 = 1 / ENL (equivalent number of looks). In a moving window with mean m and sample
variance var, the local coefficient of variation is Ci = sqrt(var) / m, and

    filtered = m + w * (z - m),   w = 1 - Cu^2 / Ci^2

A flat window (Ci <= Cu: no more variation than speckle alone) gives the window mean; an edge
or bright target (Ci >> Cu) keeps the original value. This is the weight in SNAP's Lee.java
(microwave toolbox), including the n - 1 sample variance and the "Ci < Cu gives the mean" rule.

The filter works on linear intensity (power), never on dB.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def db_to_linear(db: np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(db, dtype=np.float64) / 10.0)


def linear_to_db(intensity: np.ndarray) -> np.ndarray:
    x = np.asarray(intensity, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    positive = x > 0
    out[positive] = 10.0 * np.log10(x[positive])
    return out


def local_stats(image: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, n - 1 sample variance and sample count in a size x size window, ignoring NaN.

    Pixels outside the image do not count (zero padding of both data and counts).
    """
    x = np.asarray(image, dtype=np.float64)
    valid = np.isfinite(x)
    filled = np.where(valid, x, 0.0)
    area = float(size * size)
    n = uniform_filter(valid.astype(np.float64), size=size, mode="constant") * area
    s1 = uniform_filter(filled, size=size, mode="constant") * area
    s2 = uniform_filter(filled**2, size=size, mode="constant") * area
    n_round = np.rint(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n_round > 0, s1 / n_round, np.nan)
        var = np.where(n_round > 1, (s2 - n_round * mean**2) / (n_round - 1), 0.0)
    return mean, np.maximum(var, 0.0), n_round


def lee_filter(intensity: np.ndarray, size: int = 7, enl: float = 4.4) -> np.ndarray:
    """Lee filter on linear intensity. NaN pixels stay NaN and are ignored by their neighbours."""
    if size < 3 or size % 2 == 0:
        raise ValueError("window size must be an odd number of at least 3")
    if enl <= 0:
        raise ValueError("ENL must be positive")
    z = np.asarray(intensity, dtype=np.float64)
    mean, var, _ = local_stats(z, size)
    cu2 = 1.0 / enl
    out = mean.copy()  # default: window mean (flat area, or zero variance)
    with np.errstate(divide="ignore", invalid="ignore"):
        ci2 = var / mean**2
        edge = (mean > 0) & (var > 0) & (ci2 >= cu2)
        w = 1.0 - cu2 / ci2
    out[edge] = z[edge] * w[edge] + mean[edge] * (1.0 - w[edge])
    out[~np.isfinite(z)] = np.nan
    return out


def estimate_enl(intensity: np.ndarray) -> float:
    """ENL of a patch that should be uniform: mean^2 / variance of linear intensity."""
    x = np.asarray(intensity, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2 or x.var(ddof=1) == 0:
        return float("nan")
    return float(x.mean() ** 2 / x.var(ddof=1))

"""Shared scoring for every method: per-chip counts and areas, pooled per event.

The threshold baselines and the networks are scored by these same functions, so their numbers
can be compared directly.
"""

from __future__ import annotations

import numpy as np

from sarflood.area import row_pixel_areas_m2
from sarflood.metrics import scores
from sarflood.sen1floods11 import Chip

COUNT_KEYS = ("tp", "fp", "fn", "tn", "pred_m2", "label_m2")


def chip_counts(pred_water: np.ndarray, chip: Chip) -> dict[str, float]:
    """Confusion counts over valid pixels, plus predicted and labelled water area in m²."""
    valid = chip.valid
    truth = chip.label == 1
    pred = np.asarray(pred_water, dtype=bool)
    row_m2 = row_pixel_areas_m2(chip.transform, valid.shape[0])
    area = np.broadcast_to(row_m2[:, None], valid.shape)
    return {
        "tp": float((pred & truth & valid).sum()),
        "fp": float((pred & ~truth & valid).sum()),
        "fn": float((~pred & truth & valid).sum()),
        "tn": float((~pred & ~truth & valid).sum()),
        "pred_m2": float(area[pred & valid].sum()),
        "label_m2": float(area[truth & valid].sum()),
    }


def pool(rows: list[dict]) -> dict[str, float]:
    return {k: float(sum(r[k] for r in rows)) for k in COUNT_KEYS}


def bootstrap_mean_ci(diff: np.ndarray, draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile interval of the mean of per-event differences.

    Events are resampled with replacement, so the interval reflects how much the mean would
    move with a different set of 11 floods, not pixel-level noise.
    """
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(draws, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_pooled_iou(counts: np.ndarray, draws: int = 10_000, seed: int = 0) -> np.ndarray:
    """Pooled IoU of every method for resampled sets of spatial blocks.

    counts has shape (blocks, methods, 3) with the TP, FP and FN of each block (pixels or
    km²). Each draw picks as many blocks as there are, with replacement, adds up their counts
    and computes IoU = TP / (TP + FP + FN). The same blocks are used for every method in a
    draw, so differences between methods are paired. Returns an array (draws, methods).
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    weights = np.zeros((draws, n))
    np.add.at(weights, (np.arange(draws)[:, None], idx), 1.0)
    totals = np.einsum("db,bmk->dmk", weights, counts)
    tp, fp, fn = totals[..., 0], totals[..., 1], totals[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)


def summarise(rows: list[dict], method: str, band: str, scope: str) -> dict:
    """Pooled scores and area error for a group of chips (usually one event)."""
    p = pool(rows)
    s = scores(p["tp"], p["fp"], p["fn"], p["tn"])
    err = (p["pred_m2"] - p["label_m2"]) / 1e6
    label_km2 = p["label_m2"] / 1e6
    return {
        "method": method,
        "band": band,
        "scope": scope,
        "chips": len(rows),
        **{k: round(v, 4) for k, v in s.items()},
        "label_water_km2": round(label_km2, 3),
        "pred_water_km2": round(p["pred_m2"] / 1e6, 3),
        "area_error_km2": round(err, 3),
        "area_error_pct": round(100 * err / label_km2, 1) if label_km2 > 0 else np.nan,
    }

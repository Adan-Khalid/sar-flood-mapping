"""Tests for Otsu, the tuned threshold and exact counting from histograms."""

import numpy as np
import pytest

from sarflood.threshold import (
    BIN_DB,
    EDGES,
    best_threshold,
    counts_below,
    histogram_db,
    otsu_from_histogram,
    otsu_threshold,
)


def brute_force_otsu(counts):
    """Reference: minimise the within-class variance by trying every edge."""
    centres = (EDGES[:-1] + EDGES[1:]) / 2
    best, best_k = np.inf, None
    for k in range(1, len(counts)):
        left, right = counts[:k], counts[k:]
        if left.sum() == 0 or right.sum() == 0:
            continue
        within = 0.0
        for c, x in ((left, centres[:k]), (right, centres[k:])):
            m = (c * x).sum() / c.sum()
            within += (c * (x - m) ** 2).sum()
        if within < best - 1e-9:
            best, best_k = within, k
    return EDGES[best_k]


def test_otsu_splits_two_humps_in_the_middle():
    rng = np.random.default_rng(0)
    water = rng.normal(-22, 1.5, 50_000)
    land = rng.normal(-14, 1.5, 50_000)
    t = otsu_threshold(np.concatenate([water, land]))
    assert t == pytest.approx(-18.0, abs=0.3)


def test_otsu_matches_brute_force_on_skewed_data():
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(-24, 2.0, 3_000), rng.normal(-15, 3.0, 20_000)])
    counts = histogram_db(values)
    assert otsu_from_histogram(counts) == pytest.approx(brute_force_otsu(counts))


def test_otsu_needs_two_bins():
    assert np.isnan(otsu_threshold(np.full(100, -20.0)))
    assert np.isnan(otsu_threshold(np.array([np.nan, np.nan])))


def test_counts_below_is_exact_on_bin_edges():
    rng = np.random.default_rng(2)
    values = rng.uniform(-40, 0, 10_000)
    hist = histogram_db(values)
    for t in (EDGES[100], EDGES[250], EDGES[333]):
        assert counts_below(hist, t) == (values < t).sum()
    assert counts_below(hist, float("nan")) == 0


def test_values_outside_range_are_clipped_not_lost():
    hist = histogram_db(np.array([-90.0, -20.0, 30.0, np.nan]))
    assert hist.sum() == 3
    assert hist[0] == 1 and hist[-1] == 1


def test_best_threshold_separates_clean_classes():
    water = histogram_db(np.full(500, -22.0))
    dry = histogram_db(np.full(1500, -12.0))
    t, iou = best_threshold(water, dry)
    assert iou == pytest.approx(1.0)
    assert -22.0 < t <= -12.0 + BIN_DB

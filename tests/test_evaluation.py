import numpy as np
import pytest

from sarflood.evaluation import bootstrap_mean_ci, bootstrap_pooled_iou, summarise


def test_bootstrap_of_constant_difference_is_that_constant():
    lo, hi = bootstrap_mean_ci(np.full(11, 0.04))
    assert lo == pytest.approx(0.04)
    assert hi == pytest.approx(0.04)


def test_bootstrap_interval_brackets_the_mean_and_is_repeatable():
    diff = np.array([0.08, -0.004, 0.034, 0.008, 0.004, 0.015, 0.036, 0.01, 0.059, 0.103, 0.111])
    lo, hi = bootstrap_mean_ci(diff)
    assert lo < diff.mean() < hi
    assert (lo, hi) == bootstrap_mean_ci(diff)  # fixed seed


def test_bootstrap_interval_crosses_zero_for_mixed_signs():
    lo, hi = bootstrap_mean_ci(np.array([0.03, -0.03, 0.02, -0.02, 0.01, -0.01]))
    assert lo < 0 < hi


def test_summarise_pools_counts_before_scoring():
    # Two chips: one perfect, one completely wrong. Pooled IoU is 50 / (50 + 50) = 0.5,
    # not the mean of per-chip IoUs (1 and 0), which would also be 0.5 only by chance here;
    # the third chip (no water at all) has no IoU of its own but still adds false water.
    rows = [
        {"tp": 50, "fp": 0, "fn": 0, "tn": 50, "pred_m2": 5e5, "label_m2": 5e5},
        {"tp": 0, "fp": 25, "fn": 25, "tn": 50, "pred_m2": 2.5e5, "label_m2": 2.5e5},
        {"tp": 0, "fp": 10, "fn": 0, "tn": 90, "pred_m2": 1e5, "label_m2": 0.0},
    ]
    s = summarise(rows, "m", "vh", "event")
    assert s["chips"] == 3
    assert s["iou"] == pytest.approx(50 / (50 + 35 + 25), abs=1e-4)
    assert s["label_water_km2"] == pytest.approx(0.75)
    assert s["area_error_km2"] == pytest.approx(0.1)
    assert s["area_error_pct"] == pytest.approx(13.3, abs=0.05)


def test_bootstrap_pooled_iou_identical_blocks_give_one_value():
    counts = np.tile(np.array([[[6.0, 2.0, 2.0]]]), (5, 1, 1))  # IoU 0.6 in every block
    ious = bootstrap_pooled_iou(counts, draws=200)
    assert ious.shape == (200, 1)
    assert np.allclose(ious, 0.6)


def test_bootstrap_pooled_iou_is_paired_and_brackets_the_pooled_value():
    rng = np.random.default_rng(1)
    a = rng.uniform(1, 10, size=(30, 1, 3))
    b = a.copy()
    b[:, :, 0] += 1.0  # method b has one more TP in every block, so it is always better
    counts = np.concatenate([a, b], axis=1)
    ious = bootstrap_pooled_iou(counts, draws=2000)
    assert (ious[:, 1] > ious[:, 0]).all()
    tp, fp, fn = a[:, 0].sum(axis=0)
    pooled = tp / (tp + fp + fn)
    lo, hi = np.percentile(ious[:, 0], [2.5, 97.5])
    assert lo < pooled < hi

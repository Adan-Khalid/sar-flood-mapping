"""Tests for the Lee filter, including a pixel-by-pixel copy of SNAP's Lee.java logic."""

import numpy as np
import pytest

from sarflood.speckle import db_to_linear, estimate_enl, lee_filter, linear_to_db


def snap_lee_reference(z, size, enl):
    """Slow reference: SNAP's getLeeValue applied pixel by pixel (NaN = no data)."""
    h, w = z.shape
    r = size // 2
    cu2 = 1.0 / enl
    out = np.full(z.shape, np.nan)
    for i in range(h):
        for j in range(w):
            if not np.isfinite(z[i, j]):
                continue
            win = z[max(0, i - r) : i + r + 1, max(0, j - r) : j + r + 1]
            win = win[np.isfinite(win)]
            mean = win.mean()
            var = win.var(ddof=1) if win.size > 1 else 0.0
            if mean <= 0 or var <= 0:
                out[i, j] = mean
                continue
            ci2 = var / mean**2
            if ci2 < cu2:
                out[i, j] = mean
                continue
            wgt = 1 - cu2 / ci2
            out[i, j] = z[i, j] * wgt + mean * (1 - wgt)
    return out


def test_matches_snap_logic_pixel_by_pixel():
    rng = np.random.default_rng(3)
    base = np.where(np.arange(40)[None, :] < 20, 0.005, 0.08) * np.ones((30, 40))
    z = base * rng.gamma(4.4, 1 / 4.4, base.shape)
    z[5, 7] = np.nan
    z[12:14, 30:33] = np.nan
    fast = lee_filter(z, size=7, enl=4.4)
    slow = snap_lee_reference(z, size=7, enl=4.4)
    np.testing.assert_allclose(fast, slow, rtol=1e-9, atol=1e-15, equal_nan=True)


def test_flat_area_is_smoothed_and_mean_kept():
    rng = np.random.default_rng(4)
    looks = 4.4
    z = 0.02 * rng.gamma(looks, 1 / looks, (200, 200))
    assert estimate_enl(z) == pytest.approx(looks, rel=0.05)
    out = lee_filter(z, size=7, enl=looks)
    assert out.mean() == pytest.approx(z.mean(), rel=0.02)
    assert estimate_enl(out) > 5 * estimate_enl(z)


def test_constant_image_unchanged_and_nan_stays_nan():
    z = np.full((15, 15), 2.0)
    z[7, 7] = np.nan
    out = lee_filter(z, size=5)
    assert np.isnan(out[7, 7])
    np.testing.assert_allclose(out[np.isfinite(out)], 2.0)


def test_edge_keeps_far_more_contrast_than_a_plain_average():
    # Water (0.002, -27 dB) next to land (0.2, -7 dB). A 7 x 7 window straddling the edge
    # mixes both, so Lee does NOT keep the dark pixel exactly: it is pulled up to about
    # 0.017 (-17.7 dB). A plain 7 x 7 average would give 0.087 (-10.6 dB).
    z = np.where(np.arange(30)[None, :] < 15, 0.002, 0.2) * np.ones((30, 30))
    out = lee_filter(z, size=7, enl=4.4)
    boxcar_dark = (4 * 0.002 + 3 * 0.2) / 7
    assert out[15, 14] == pytest.approx(0.0169, rel=0.02)
    assert out[15, 14] < boxcar_dark / 5
    assert out[15, 15] / out[15, 14] > 5  # a plain average keeps a ratio of about 1.3
    assert out[15, 5] == pytest.approx(0.002)  # away from the edge: unchanged


def test_bad_parameters_rejected():
    with pytest.raises(ValueError):
        lee_filter(np.ones((5, 5)), size=4)
    with pytest.raises(ValueError):
        lee_filter(np.ones((5, 5)), enl=0)


def test_db_round_trip():
    db = np.array([-25.0, -10.0, 0.0, 3.0])
    np.testing.assert_allclose(linear_to_db(db_to_linear(db)), db)
    assert np.isnan(linear_to_db(np.array([0.0, -1.0]))).all()

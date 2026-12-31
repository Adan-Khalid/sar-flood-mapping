import numpy as np
import pytest
import torch
from torch import nn

from sarflood.data import Normaliser
from sarflood.scene import pad_to_multiple, predict_window, tiles


@pytest.mark.parametrize(("height", "width"), [(10, 10), (37, 81), (1024, 1025)])
def test_tile_cores_cover_every_pixel_once(height, width):
    seen = np.zeros((height, width), dtype=int)
    for t in tiles(height, width, size=16, margin=5):
        rows, cols = t.core.toslices()
        seen[rows, cols] += 1
    assert (seen == 1).all()


@pytest.mark.parametrize(("height", "width", "offset"), [(37, 81, 8), (64, 64, 1), (16, 50, 15)])
def test_offset_grid_covers_every_pixel_once_with_moved_borders(height, width, offset):
    seen = np.zeros((height, width), dtype=int)
    grid = tiles(height, width, size=16, margin=5, offset=offset)
    for t in grid:
        rows, cols = t.core.toslices()
        seen[rows, cols] += 1
        assert t.core.width <= 16 and t.core.height <= 16
    assert (seen == 1).all()
    col_starts = sorted({int(t.core.col_off) for t in grid})
    assert col_starts[:2] == [0, offset] and all(c % 16 == offset for c in col_starts[1:])


def test_zero_offset_is_the_plain_grid_and_bad_offset_is_rejected():
    plain = [(t.core, t.outer) for t in tiles(40, 50, size=16, margin=3)]
    assert plain == [(t.core, t.outer) for t in tiles(40, 50, size=16, margin=3, offset=0)]
    with pytest.raises(ValueError):
        tiles(40, 50, size=16, offset=16)


def test_outer_window_adds_the_margin_and_inner_finds_the_core():
    scene = np.arange(40 * 50).reshape(40, 50)
    padded = np.pad(scene, 7, constant_values=-1)  # stands in for a boundless read
    for t in tiles(40, 50, size=16, margin=7):
        assert t.outer.width == t.core.width + 14 and t.outer.height == t.core.height + 14
        r0, c0 = int(t.outer.row_off) + 7, int(t.outer.col_off) + 7
        window = padded[r0 : r0 + int(t.outer.height), c0 : c0 + int(t.outer.width)]
        rows, cols = t.core.toslices()
        assert np.array_equal(window[t.inner], scene[rows, cols])


def test_pad_to_multiple():
    x, h, w = pad_to_multiple(np.ones((2, 33, 64)))
    assert x.shape == (2, 64, 64) and (h, w) == (33, 64)
    assert x[:, 33:].sum() == 0


class Identity(nn.Module):
    """Returns the normalised VH band as the logit, so the expected output is known."""

    def forward(self, x):
        return x[:, 1:2]


def test_predict_window_keeps_band_order_shape_and_missing_pixels():
    norm = Normaliser(mean=(-10.0, -20.0), std=(1.0, 2.0))
    vv = np.full((40, 45), -10.0, dtype="float32")
    vh = np.full((40, 45), -16.0, dtype="float32")  # normalised VH = (-16 + 20) / 2 = 2
    vh[0, 0] = np.nan
    prob = predict_window(Identity(), norm, vv, vh)
    assert prob.shape == (40, 45)
    assert np.isnan(prob[0, 0])
    assert prob[5, 5] == pytest.approx(float(torch.sigmoid(torch.tensor(2.0))))


def test_apply_arrays_matches_clip_and_normalise():
    norm = Normaliser(mean=(0.0, 0.0), std=(1.0, 1.0))
    out = norm.apply_arrays(np.array([[-105.0, np.nan]]), np.array([[20.0, -5.0]]))
    assert out[0].tolist() == [[-50.0, 0.0]]  # clipped at -50 dB; missing -> 0
    assert out[1].tolist() == [[10.0, -5.0]]  # clipped at +10 dB

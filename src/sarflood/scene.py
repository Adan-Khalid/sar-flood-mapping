"""Run chip-sized methods over a whole scene, tile by tile.

A scene of 15,000 x 16,000 pixels does not fit through the network in one piece, so it is cut
into square tiles. Each tile is read with a margin of extra pixels on every side, the method
runs on the larger window, and only the core (the tile without its margin) is kept. Pixels
near a window edge see less context than pixels in the middle, so the margin keeps those
weaker edge predictions out of the map. The cores cover the scene exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rasterio.windows import Window
from torch import nn

from sarflood.data import Normaliser

NET_MULTIPLE = 32  # a ResNet U-Net halves the image five times, so sides must divide by 32


@dataclass(frozen=True)
class Tile:
    """A core window of the scene and the larger window read around it."""

    core: Window
    outer: Window

    @property
    def inner(self) -> tuple[slice, slice]:
        """Where the core sits inside an array read for the outer window."""
        r0 = int(self.core.row_off - self.outer.row_off)
        c0 = int(self.core.col_off - self.outer.col_off)
        return slice(r0, r0 + int(self.core.height)), slice(c0, c0 + int(self.core.width))


def tiles(
    height: int, width: int, size: int = 1024, margin: int = 64, offset: int = 0
) -> list[Tile]:
    """Cores of at most size x size covering the scene once, each with a margin around it.

    With an offset, the grid lines sit `offset` pixels further on in both directions (the first
    row and column of cores are then `offset` pixels wide), so the borders fall in different
    places; used to test how much the tiling changes a map.

    Outer windows may reach outside the scene; read them with boundless=True and a NaN fill,
    so a tile at the edge looks like a chip with missing pixels.
    """
    if size <= 0 or margin < 0 or not 0 <= offset < size:
        raise ValueError("size must be positive, margin not negative, 0 <= offset < size")

    def starts(n: int) -> list[int]:
        return [0, *range(offset, n, size)] if offset else list(range(0, n, size))

    out = []
    row_starts, col_starts = starts(height), starts(width)
    for r0, r1 in zip(row_starts, [*row_starts[1:], height], strict=True):
        for c0, c1 in zip(col_starts, [*col_starts[1:], width], strict=True):
            core = Window(c0, r0, c1 - c0, r1 - r0)
            outer = Window(c0 - margin, r0 - margin, c1 - c0 + 2 * margin, r1 - r0 + 2 * margin)
            out.append(Tile(core, outer))
    return out


def pad_to_multiple(x: np.ndarray, multiple: int = NET_MULTIPLE) -> tuple[np.ndarray, int, int]:
    """Zero-pad the last two axes up to a multiple; returns the padded array and the old size."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        pad = [(0, 0)] * (x.ndim - 2) + [(0, ph), (0, pw)]
        x = np.pad(x, pad)
    return x, h, w


def predict_window(
    model: nn.Module, norm: Normaliser, vv: np.ndarray, vh: np.ndarray
) -> np.ndarray:
    """Water probability for one window of VV and VH in dB (NaN = missing); NaN where missing.

    The input is prepared exactly as for the training chips (clip, normalise, missing -> 0).
    Padding added to reach a multiple of 32 is 0, the training mean, and is cut off again.
    """
    x, h, w = pad_to_multiple(norm.apply_arrays(vv, vh))
    with torch.no_grad():
        logits = model(torch.from_numpy(np.ascontiguousarray(x))[None])
    prob = torch.sigmoid(logits)[0, 0].float().numpy()[:h, :w]
    return np.where(np.isfinite(vv) & np.isfinite(vh), prob, np.nan).astype("float32")

"""Turn Sen1Floods11 chips into network inputs: clipped, normalised VV and VH, plus a loss mask.

Normalisation statistics come only from the chips the model trains on, never from the event it
is tested on.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.utils.data import Dataset

from sarflood.sen1floods11 import Chip
from sarflood.speckle import db_to_linear, lee_filter, linear_to_db

CLIP_DB = (-50.0, 10.0)


@dataclass(frozen=True)
class Normaliser:
    """Per-band mean and standard deviation in dB (band order: VV, VH)."""

    mean: tuple[float, float]
    std: tuple[float, float]

    @classmethod
    def fit(cls, chips: list[Chip]) -> Normaliser:
        total = np.zeros(2)
        total_sq = np.zeros(2)
        n = 0
        for chip in chips:
            valid = chip.valid
            for b, band in enumerate((chip.vv, chip.vh)):
                x = np.clip(band[valid].astype(np.float64), *CLIP_DB)
                total[b] += x.sum()
                total_sq[b] += (x**2).sum()
            n += int(valid.sum())
        if n == 0:
            raise ValueError("no valid pixels to fit the normaliser")
        mean = total / n
        std = np.sqrt(np.maximum(total_sq / n - mean**2, 1e-12))
        # Plain Python floats, so saved model files load with torch.load(weights_only=True).
        return cls(tuple(float(v) for v in mean.round(6)), tuple(float(v) for v in std.round(6)))

    def apply(self, chip: Chip) -> np.ndarray:
        """(2, H, W) float32; missing radar values become 0 (the training mean)."""
        return self.apply_arrays(chip.vv, chip.vh)

    def apply_arrays(self, vv: np.ndarray, vh: np.ndarray) -> np.ndarray:
        """The same for two dB arrays; VV must come first, as in the training chips."""
        out = np.empty((2, *vv.shape), dtype=np.float32)
        for b, band in enumerate((vv, vh)):
            x = (np.clip(band, *CLIP_DB) - self.mean[b]) / self.std[b]
            out[b] = np.where(np.isfinite(x), x, 0.0)
        return out


def lee_filtered(chip: Chip, size: int = 7, enl: float = 4.4) -> Chip:
    """The same chip with both bands Lee-filtered (on linear intensity, returned in dB).

    Missing values stay missing, so the chip's valid mask does not change.
    """
    vv = linear_to_db(lee_filter(db_to_linear(chip.vv), size, enl)).astype(np.float32)
    vh = linear_to_db(lee_filter(db_to_linear(chip.vh), size, enl)).astype(np.float32)
    return replace(chip, vv=vv, vh=vh)


def chip_tensors(chip: Chip, norm: Normaliser) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Input (2, H, W), target (H, W) in {0, 1}, and loss mask (H, W) of valid pixels."""
    x = norm.apply(chip)
    y = (chip.label == 1).astype(np.float32)
    mask = chip.valid.astype(np.float32)
    return x, y, mask


def augment(x: np.ndarray, y: np.ndarray, m: np.ndarray, k: int, flip: bool):
    """Rotate by k x 90 degrees, then flip left-right if asked; same for input, target, mask.

    Water has no preferred direction in a radar chip, so all 8 orientations are valid.
    """

    def tf(a: np.ndarray) -> np.ndarray:
        a = np.rot90(a, k, axes=(-2, -1))
        return np.flip(a, axis=-1) if flip else a

    return (np.ascontiguousarray(tf(a)) for a in (x, y, m))


class ChipDataset(Dataset):
    """In-memory dataset of whole 512 x 512 chips."""

    def __init__(self, chips: list[Chip], norm: Normaliser, train: bool):
        self.items = [chip_tensors(c, norm) for c in chips]
        self.ids = [c.chip_id for c in chips]
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        x, y, m = self.items[i]
        if self.train:
            # torch's generator is seeded per DataLoader worker, so workers do not repeat
            # each other's augmentations.
            k, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))
            x, y, m = augment(x, y, m, k, flip)
        return torch.from_numpy(x), torch.from_numpy(y)[None], torch.from_numpy(m)[None]

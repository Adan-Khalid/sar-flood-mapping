"""Measure the equivalent number of looks (ENL) of the training chips, to set the Lee filter.

ENL = mean^2 / variance of linear intensity over a patch that should be uniform. Here: every
non-overlapping 9 x 9 window that lies entirely in hand-labelled dry land. Mixed windows (field
edges, buildings) give low values, and the resampling done by terrain correction makes nearby
pixels correlated, which gives high values. The most common value (the mode) is the usual
estimate. ESA's nominal value for Sentinel-1 IW GRDH is 4.4.

Usage:
    uv run python -I scripts/measure_enl.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from sarflood.sen1floods11 import load_chip
from sarflood.speckle import db_to_linear

WINDOW = 9
BINS = np.arange(0.0, 20.0001, 0.25)


def window_enl(x: np.ndarray, keep: np.ndarray, size: int) -> np.ndarray:
    """ENL of every non-overlapping size x size window that is fully inside `keep`."""
    h, w = (x.shape[0] // size) * size, (x.shape[1] // size) * size
    blocks = x[:h, :w].reshape(h // size, size, w // size, size).swapaxes(1, 2)
    inside = keep[:h, :w].reshape(h // size, size, w // size, size).swapaxes(1, 2).all(axis=(2, 3))
    blocks = blocks[inside].reshape(-1, size * size)
    var = blocks.var(axis=1, ddof=1)
    ok = var > 0
    return blocks[ok].mean(axis=1) ** 2 / var[ok]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--out", type=Path, default=Path("reports/speckle"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    chip_ids = sorted(pd.read_csv("reports/data/chip_stats.csv")["chip_id"])
    values = {"vv": [], "vh": []}
    for cid in tqdm(chip_ids, unit="chip"):
        chip = load_chip(args.root, cid)
        dry = (chip.label == 0) & chip.valid
        for band in values:
            values[band].append(window_enl(db_to_linear(getattr(chip, band)), dry, WINDOW))

    rows, hist = [], {"bin_low": BINS[:-1], "bin_high": BINS[1:]}
    for band, parts in values.items():
        enl = np.concatenate(parts)
        counts, _ = np.histogram(enl, bins=BINS)
        hist[band] = counts
        k = int(np.argmax(counts))
        p = np.percentile(enl, [25, 50, 75, 90])
        rows.append(
            {
                "band": band,
                "windows": enl.size,
                "mode_low": BINS[k],
                "mode_high": BINS[k + 1],
                "p25": p[0],
                "median": p[1],
                "p75": p[2],
                "p90": p[3],
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "enl_summary.csv", index=False, float_format="%.2f")
    pd.DataFrame(hist).to_csv(args.out / "enl_histogram.csv", index=False)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

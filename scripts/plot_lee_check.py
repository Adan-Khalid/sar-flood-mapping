"""Figure: what the Lee filter does to a radar chip, and the measured speckle level (ENL).

  reports/figures/lee_filter_check.png

Panels: one chip before and after a 7 x 7 Lee filter (ENL 4.4), the chip's water and dry
histograms before and after, and the ENL measured on all dry-land windows of the training
data (from scripts/measure_enl.py).

Usage:
    uv run python -I scripts/plot_lee_check.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sarflood.sen1floods11 import load_chip
from sarflood.speckle import db_to_linear, lee_filter, linear_to_db
from sarflood.threshold import EDGES, histogram_db
from sarflood.viz import WATER_COLOUR, add_scalebar, use_style

CHIP = "Paraguay_822142"  # rivers and oxbow lakes: many water-land edges
SIZE, ENL = 7, 4.4
CROP = (slice(128, 384), slice(128, 384))  # 256 x 256 pixel window, about 2.5 km
DRY_COLOUR = "#E69F00"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures/lee_filter_check.png"))
    args = parser.parse_args()
    use_style()

    chip = load_chip(args.root, CHIP)
    raw = chip.vh
    lee = linear_to_db(lee_filter(db_to_linear(raw), SIZE, ENL))
    stats = pd.read_csv("reports/data/chip_stats.csv").set_index("chip_id")
    px_m = float(stats.loc[CHIP, "pixel_width_m"])
    lo, hi = np.nanpercentile(raw[chip.valid], [2, 98])

    fig = plt.figure(figsize=(12, 7.6))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
    for k, (img, title) in enumerate(((raw, "Before: VH as delivered"), (lee, "After: 7 x 7 Lee"))):
        ax = fig.add_subplot(grid[0, k])
        ax.imshow(img[CROP], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        add_scalebar(ax, px_m, 500, "500 m", pad_px=10)

    # Water outline from the hand label, on the filtered image, to show edges are kept.
    ax = fig.add_subplot(grid[0, 2])
    ax.imshow(lee[CROP], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    ax.contour(chip.label[CROP] == 1, levels=[0.5], colors=[WATER_COLOUR], linewidths=0.8)
    ax.set_title("After, with the hand-labelled water outline", loc="left", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)

    # Histograms of the whole chip before and after.
    ax = fig.add_subplot(grid[1, 0:2])
    centres = (EDGES[:-1] + EDGES[1:]) / 2
    water, dry = chip.valid & (chip.label == 1), chip.valid & (chip.label == 0)
    for img, style, tag in ((raw, ":", "before"), (lee, "-", "after Lee")):
        for mask, colour, name in ((water, WATER_COLOUR, "water"), (dry, DRY_COLOUR, "dry")):
            h = histogram_db(img[mask])
            ax.plot(
                centres, h / h.sum() / 0.1, ls=style, color=colour, lw=1.5, label=f"{name}, {tag}"
            )
    ax.set_xlim(-35, -5)
    ax.set_xlabel("VH backscatter (dB)")
    ax.set_ylabel("Share of pixels per dB")
    ax.set_title(
        f"Whole chip {CHIP}: the two humps get narrower, so they overlap less",
        loc="left",
        fontsize=10,
    )
    ax.legend(ncol=2, fontsize=8.5)

    # ENL measured on the training data.
    enl = pd.read_csv("reports/speckle/enl_histogram.csv")
    summary = pd.read_csv("reports/speckle/enl_summary.csv").set_index("band")
    ax = fig.add_subplot(grid[1, 2])
    centres_enl = (enl["bin_low"] + enl["bin_high"]) / 2
    for band, colour in (("vh", "#0072B2"), ("vv", "#009E73")):
        mode = summary.loc[band, ["mode_low", "mode_high"]].mean()
        ax.plot(
            centres_enl,
            enl[band] / 1e3,
            color=colour,
            lw=1.4,
            label=f"{band.upper()}, mode {mode:.1f}",
        )
    # ESA value for IW GRD High Resolution: SentiWiki "S1 products", Table 6.
    ax.axvline(4.4, color="black", ls="--", lw=1.0)
    ax.annotate(
        "ESA value for\nIW GRDH: ENL 4.4",
        xy=(4.4, ax.get_ylim()[1] * 0.25),
        xytext=(8.0, ax.get_ylim()[1] * 0.55),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.8},
    )
    ax.set_xlim(0, 15)
    ax.set_xlabel("ENL of a 9 x 9 dry-land window")
    ax.set_ylabel("Windows (thousands)")
    n_windows = int(summary.loc["vh", "windows"])
    ax.set_title(f"Measured speckle level, {n_windows:,} windows", loc="left", fontsize=10)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Speckle filter check: Lee filter written to match ESA SNAP, ENL taken from the data",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.01,
        -0.01,
        "Sen1Floods11 hand-labelled chips. Grey stretch "
        f"{lo:.1f} to {hi:.1f} dB, north up. Contains modified Copernicus Sentinel data.",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

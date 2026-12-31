"""Small map furniture shared by the figures: scale bar and north arrow."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

STYLE = Path(__file__).resolve().parents[2] / "assets" / "style.mplstyle"
WATER_COLOUR = "#0072B2"
UNLABELLED_COLOUR = "#E69F00"


def use_style() -> None:
    """Apply the shared figure style if the repo's style file is present."""
    if STYLE.is_file():
        plt.style.use(STYLE)


def add_scalebar(
    ax: Axes, pixel_size_m: float, length_m: float, label: str, pad_px: float = 18
) -> None:
    """Draw a black-and-white scale bar in the lower left of an image axis (pixel coordinates)."""
    length_px = length_m / pixel_size_m
    x0 = pad_px
    y0 = ax.get_ylim()[0] - pad_px  # image axes: y grows downwards
    height = 6
    ax.add_patch(
        plt.Rectangle((x0, y0 - height), length_px / 2, height, fc="black", ec="black", lw=0.8)
    )
    ax.add_patch(
        plt.Rectangle(
            (x0 + length_px / 2, y0 - height), length_px / 2, height, fc="white", ec="black", lw=0.8
        )
    )
    ax.text(
        x0 + length_px / 2,
        y0 - height - 6,
        label,
        ha="center",
        va="bottom",
        fontsize=7,
        color="black",
        bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 1},
    )


def add_north_arrow(ax: Axes, x: float, y: float, size: float = 0.08) -> None:
    """North arrow in axis-fraction coordinates (images here are always north-up)."""
    ax.annotate(
        "N",
        xy=(x, y),
        xytext=(x, y - size),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.2},
    )

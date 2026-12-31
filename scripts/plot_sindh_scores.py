"""Figures for the Sindh test against the Kuro Siwo expert outlines (from scripts/score_sindh.py).

  reports/figures/sindh_agreement_11sep.png  where the Lee threshold and the U-Net agree with
                                             the outlines on 11 Sep (all water), 80 m blocks
  reports/figures/sindh_scores.png           IoU with bootstrap 95 % intervals on 11 Sep for
                                             the three ways of scoring, and all-water IoU on
                                             every date (which image the outlines match)

Usage:
    uv run python -I scripts/plot_sindh_scores.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from sarflood.sindh import study_area, water_band
from sarflood.viz import use_style

DATE = "2022-09-11"
STEP = 8
NODATA = 255
MAP_METHODS = {  # panels; a method that has not been mapped is skipped
    "vh_tuned_lee": "Tuned VH threshold, Lee",
    "unet_final": "U-Net, all 11 events",
    "terramind_final": "TerraMind, all 11 events",
}
METHOD_NAMES = {
    "vh_otsu_lee": "Otsu on each scene (VH, Lee)",
    "vh_tuned": "Tuned VH threshold",
    "vh_tuned_lee": "Tuned VH threshold, Lee",
    "unet_final": "U-Net, all 11 events",
    "unet_final_no_pakistan": "U-Net, without Pakistan 2017",
    "terramind_final": "TerraMind, all 11 events",
    "terramind_final_no_pakistan": "TerraMind, without Pakistan 2017",
}
SCHEME_NAMES = {
    "all_water": "All water\n(flood and permanent water)",
    "flood_only": "Flood only\n(permanent water left out)",
    "new_water": "New water against 26 May\n(flood only)",
}
DATE_STYLE = {  # same colours as the other Sindh figures
    "2022-05-26": ("#E69F00", "26 May"),
    "2022-08-30": ("#0072B2", "30 Aug"),
    "2022-09-11": ("#CC79A7", "11 Sep"),
}
# classes: 0 both dry, 1 both water, 2 false water, 3 missed water (same colours as the
# failure-case figure of the training events)
CLASSES = [("Dry in both", "#EDEDED"), ("Water in both", "#0072B2"),
           ("Mapped water, outlines dry", "#D55E00"), ("Missed water", "#F0E442")]  # fmt: skip
TOWNS = {"Larkana": (68.21015, 27.55648), "Dadu": (67.7805, 26.72748)}


def block_mode(classes: np.ndarray) -> np.ndarray:
    """Most common class (0 to 3) of every STEP x STEP block; 255 where all pixels are 255."""
    h, w = classes.shape[0] // STEP, classes.shape[1] // STEP
    blocks = classes[: h * STEP, : w * STEP].reshape(h, STEP, w, STEP)
    counts = np.stack([(blocks == k).sum(axis=(1, 3)) for k in range(len(CLASSES))])
    mode = counts.argmax(axis=0).astype("uint8")
    return np.where(counts.sum(axis=0) > 0, mode, NODATA)


def agreement_figure(args, outline: np.ndarray) -> None:
    with rasterio.open(args.labels) as src:
        label = src.read(1)
        small = src.transform * src.transform.scale(STEP, STEP)
    truth = np.isin(label, (1, 2))
    scored = set(pd.read_csv(args.reports / "scores.csv").method)  # only complete map sets
    panels = {m: t for m, t in MAP_METHODS.items() if m in scored}
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 6.2), squeeze=False)
    axes = axes[0]
    for ax, (method, title) in zip(axes, panels.items(), strict=True):
        tif, band = water_band(args.maps, DATE, method)
        with rasterio.open(tif) as src:
            pred = src.read(band)
        classes = np.full(label.shape, NODATA, dtype="uint8")
        ok = (label != NODATA) & (pred != NODATA)
        water = pred == 1
        classes[ok & ~water & ~truth] = 0
        classes[ok & water & truth] = 1
        classes[ok & water & ~truth] = 2
        classes[ok & ~water & truth] = 3
        shown = np.ma.masked_equal(block_mode(classes), NODATA)
        h, w = shown.shape
        extent = (small.c, small.c + small.a * w, small.f + small.e * h, small.f)
        cmap = ListedColormap([c for _, c in CLASSES])
        ax.imshow(shown, cmap=cmap, vmin=-0.5, vmax=len(CLASSES) - 0.5, extent=extent,
                  interpolation="nearest")  # fmt: skip
        ax.plot(outline[:, 0], outline[:, 1], color="#222222", lw=0.8)
        for town, (lon, lat) in TOWNS.items():
            ax.plot(lon, lat, marker="o", ms=4, color="white", mec="black", mew=0.8)
            ax.annotate(town, (lon, lat), xytext=(5, 4), textcoords="offset points",
                        fontsize=8, bbox={"fc": "white", "ec": "none", "alpha": 0.8,
                                          "pad": 1})  # fmt: skip
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_aspect(1 / np.cos(np.radians(27.2)))
        ax.grid(False)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("Longitude (degrees east)", fontsize=8)
    axes[0].set_ylabel("Latitude (degrees north)", fontsize=8)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    handles = [Patch(fc=c, ec="#999999", lw=0.5, label=n) for n, c in CLASSES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=4,
               frameon=False, fontsize=9)  # fmt: skip
    fig.subplots_adjust(top=0.84, wspace=0.06)
    fig.suptitle("Sindh, 11 Sep 2022: water maps against the Kuro Siwo expert outlines",
                 x=0.01, y=0.99, ha="left", fontsize=12, fontweight="bold")  # fmt: skip
    fig.text(0.01, -0.01, "Contains modified Copernicus Sentinel data 2022. Outlines: Kuro "
             "Siwo (Bountos et al. 2024), flood and permanent water. Each 80 m block shows "
             "its most common class.", va="top", fontsize=8, color="#444444")  # fmt: skip
    fig.savefig(args.figures / "sindh_agreement_11sep.png")
    plt.close(fig)


def scores_figure(args) -> None:
    s = pd.read_csv(args.reports / "scores.csv").query("zone == 'Study area'")
    methods = [m for m in METHOD_NAMES if m in set(s.method)]
    y = np.arange(len(methods))[::-1]
    fig, axes = plt.subplots(1, len(SCHEME_NAMES) + 1, figsize=(15, 4.4), sharey=True)
    for ax, (scheme, title) in zip(axes, SCHEME_NAMES.items(), strict=False):
        rows = s[(s.date == DATE) & (s.scheme == scheme)].set_index("method").loc[methods]
        ax.hlines(y, rows.iou_lo, rows.iou_hi, color="#555555", lw=2)
        ax.plot(rows.iou, y, "o", ms=8, color="#222222", mec="white", mew=1)
        for yi, v in zip(y, rows.iou, strict=True):
            ax.annotate(f"{v:.3f}", (v, yi), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color="#222222")  # fmt: skip
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("IoU on 11 Sep (95 % interval)")
    last = axes[-1]
    for date, (colour, name) in DATE_STYLE.items():
        rows = s[(s.date == date) & (s.scheme == "all_water")].set_index("method")
        if rows.empty:
            continue
        last.plot(rows.loc[methods].iou, y, "o", ms=8, color=colour, mec="white", mew=1,
                  label=name)  # fmt: skip
    last.set_title("All water, every date\n(the outlines fit one image)", loc="left", fontsize=10)
    last.set_xlabel("IoU against the same outlines")
    # above the panel, so it never covers a row of dots
    last.legend(loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=3, fontsize=8, frameon=False,
                handletextpad=0.2, columnspacing=0.8)  # fmt: skip
    axes[0].set_yticks(y, [METHOD_NAMES[m] for m in methods])
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(top=0.78, wspace=0.16)
    fig.suptitle("Sindh study area: scores against the Kuro Siwo expert outlines", x=0.01,
                 y=0.99, ha="left", fontsize=12, fontweight="bold")  # fmt: skip
    fig.text(0.01, -0.03, "Data: reports/sindh/scores.csv. Intervals: 10,000 bootstrap draws "
             "of 10 km blocks. Each method's settings fixed before its first Sindh map; nothing "
             "tuned on the outlines.", va="top",
             fontsize=8, color="#444444")  # fmt: skip
    fig.savefig(args.figures / "sindh_scores.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/sindh/kurosiwo_labels.tif"))  # fmt: skip
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    args = parser.parse_args()
    use_style()
    outline = np.asarray(study_area(args.study_area).exterior.coords)
    agreement_figure(args, outline)
    scores_figure(args)
    print("Saved sindh_agreement_11sep.png and sindh_scores.png")


if __name__ == "__main__":
    main()

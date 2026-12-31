"""Figure: TU Wien's flood map next to TerraMind and the U-Net, all against the expert outlines.

Flood only, 11 Sep 2022 (permanent water left out, as in E7 and E8). Three maps at 80 m (the
most common class of each 8 x 8 pixel block) and a panel of the scores from
reports/sindh/tuwien_scores.csv with their 95 % intervals, on all pixels and on the pixels TU
Wien maps.

Output: reports/figures/sindh_tuwien.png

Usage:
    uv run python -I scripts/plot_tuwien.py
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

DATE, STEP, NODATA = "2022-09-11", 8, 255
DRY, PERMANENT, FLOOD = 0, 1, 2
PANELS = {"tuwien": "TU Wien (same image)", "terramind_final": "TerraMind",
          "unet_final": "U-Net"}  # fmt: skip
NAMES = {"tuwien": "TU Wien", "terramind_final": "TerraMind", "unet_final": "U-Net",
         "vh_tuned_lee": "Lee threshold"}  # fmt: skip
CLASSES = [("Dry in both", "#EDEDED"), ("Flood in both", "#0072B2"),
           ("Mapped flood, outlines dry", "#D55E00"), ("Missed flood", "#F0E442"),
           ("Permanent water (left out)", "#9ECAE1"),
           ("Masked by TU Wien (no answer)", "#8C8C8C")]  # fmt: skip
PIXELS = {"full": ("All pixels (masked = no flood)", "#222222", "o"),
          "tuwien_area": ("Only pixels TU Wien maps", "#0072B2", "s")}  # fmt: skip


def block_mode(classes: np.ndarray) -> np.ndarray:
    h, w = classes.shape[0] // STEP, classes.shape[1] // STEP
    blocks = classes[: h * STEP, : w * STEP].reshape(h, STEP, w, STEP)
    counts = np.stack([(blocks == k).sum(axis=(1, 3)) for k in range(len(CLASSES))])
    return np.where(counts.sum(axis=0) > 0, counts.argmax(axis=0), NODATA).astype("uint8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/sindh/kurosiwo_labels.tif"))  # fmt: skip
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    args = parser.parse_args()
    use_style()

    with rasterio.open(args.labels) as src:
        label = src.read(1)
        small = src.transform * src.transform.scale(STEP, STEP)
    with rasterio.open(args.maps / f"{DATE}_tuwien_flood.tif") as src:
        tw = src.read(1)
    geom = study_area(args.study_area)
    outline = np.asarray(geom.exterior.coords if geom.geom_type == "Polygon"
                         else max(geom.geoms, key=lambda g: g.area).exterior.coords)  # fmt: skip

    fig = plt.figure(figsize=(17, 6.4))
    maps_grid = fig.add_gridspec(1, 3, wspace=0.06, left=0.04, right=0.70, top=0.80,
                                 bottom=0.10)  # fmt: skip
    cmap = ListedColormap([c for _, c in CLASSES])
    for k, (method, title) in enumerate(PANELS.items()):
        ax = fig.add_subplot(maps_grid[0, k])
        if method == "tuwien":
            pred = tw
        else:
            path, band = water_band(args.maps, DATE, method)
            with rasterio.open(path) as src:
                pred = src.read(band)
        classes = np.full(label.shape, NODATA, dtype="uint8")
        ok = (label != NODATA) & (pred != NODATA)
        wet, dry, yes = label == FLOOD, label == DRY, pred == 1
        classes[ok & dry & ~yes] = 0
        classes[ok & wet & yes] = 1
        classes[ok & dry & yes] = 2
        classes[ok & wet & ~yes] = 3
        classes[(label == PERMANENT) & (pred != NODATA)] = 4
        if method == "tuwien":
            classes[(label != NODATA) & (tw == NODATA)] = 5
        shown = np.ma.masked_equal(block_mode(classes), NODATA)
        h, w = shown.shape
        extent = (small.c, small.c + small.a * w, small.f + small.e * h, small.f)
        ax.imshow(shown, cmap=cmap, vmin=-0.5, vmax=len(CLASSES) - 0.5, extent=extent,
                  interpolation="nearest")  # fmt: skip
        ax.plot(outline[:, 0], outline[:, 1], color="#222222", lw=0.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_aspect(1 / np.cos(np.radians(27.2)))
        ax.grid(False)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("Longitude (degrees east)", fontsize=8)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Latitude (degrees north)", fontsize=8)

    scores = pd.read_csv(args.reports / "sindh" / "tuwien_scores.csv")
    ax = fig.add_axes((0.79, 0.10, 0.20, 0.70))
    methods = list(NAMES)
    y = np.arange(len(methods))[::-1]
    for offset, (pixels, (label_text, colour, marker)) in zip((0.15, -0.15), PIXELS.items(),
                                                             strict=True):  # fmt: skip
        part = scores[scores["pixels"] == pixels].set_index("method").loc[methods]
        ax.errorbar(part["iou"], y + offset, xerr=[part["iou"] - part["iou_lo"],
                    part["iou_hi"] - part["iou"]], fmt=marker, color=colour, ms=6,
                    capsize=0, lw=1.5, label=label_text)  # fmt: skip
        for yy, v, hi in zip(y + offset, part["iou"], part["iou_hi"], strict=True):
            ax.annotate(f"{v:.3f}", (hi, yy), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=colour)  # fmt: skip
    ax.set_yticks(y, [NAMES[m] for m in methods])
    ax.set_ylim(-0.6, len(methods) - 0.1)
    ax.set_xlim(0.6, 0.92)
    ax.set_xlabel("Flood-only IoU on 11 Sep (95 % interval)")
    ax.set_title("Scores against the expert outlines", loc="left", fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.06), fontsize=8, frameon=False)
    ax.grid(axis="y", visible=False)

    handles = [Patch(fc=c, ec="#999999", lw=0.5, label=n) for n, c in CLASSES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=6,
               frameon=False, fontsize=9)  # fmt: skip
    fig.suptitle("Sindh, 11 Sep 2022: TU Wien's change-detection map against my "
                 "single-image maps", x=0.01, y=0.99, ha="left", fontsize=12,
                 fontweight="bold")  # fmt: skip
    fig.text(0.01, 0.0, "Contains modified Copernicus Sentinel data 2022. TU Wien flood maps "
             "(Roth et al. 2023), CC BY 4.0. Outlines: Kuro Siwo (Bountos et al. 2024). "
             "Data: reports/sindh/tuwien_scores.csv.", va="top", fontsize=8,
             color="#444444")  # fmt: skip
    out = args.reports / "figures" / "sindh_tuwien.png"
    fig.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

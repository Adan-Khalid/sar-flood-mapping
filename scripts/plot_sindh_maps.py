"""Figures of the Sindh water maps made by scripts/map_sindh.py.

  reports/figures/sindh_water_maps.png  share of water in each 80 m block, for the tuned VH
                                        threshold (Lee) and the U-Net, on every date
  reports/figures/sindh_water_km2.png   water km² per method and date, and new water against
                                        26 May (from reports/sindh/water_km2.csv and
                                        new_water_km2.csv)

Usage:
    uv run python -I scripts/plot_sindh_maps.py --dates 2022-05-26 2022-08-30 2022-09-11
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from shapely.geometry import shape

from sarflood.sindh import water_band
from sarflood.viz import WATER_COLOUR, use_style

STEP = 8  # 80 m blocks for the maps
NODATA = 255
DATE_STYLE = {  # same colours as reports/figures/sindh_vh_by_date.png
    "2022-05-26": ("#E69F00", "26 May (before the monsoon)"),
    "2022-08-30": ("#0072B2", "30 Aug (flood peak)"),
    "2022-09-11": ("#CC79A7", "11 Sep (expert outlines)"),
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
MAP_METHODS = ("vh_tuned_lee", "unet_final", "terramind_final")  # rows; skipped if not mapped
TOWNS = {"Larkana": (68.21015, 27.55648), "Dadu": (67.7805, 26.72748)}
SHARE_CMAP = LinearSegmentedColormap.from_list("water_share", ["#F2F2F2", WATER_COLOUR])


def water_share(tif: Path, band: int) -> tuple[np.ndarray, rasterio.Affine]:
    """Share of water among mapped pixels in each STEP x STEP block (NaN where none mapped)."""
    with rasterio.open(tif) as src:
        h, w = src.height // STEP, src.width // STEP
        a = src.read(band)[: h * STEP, : w * STEP].reshape(h, STEP, w, STEP)
        small = src.transform * src.transform.scale(STEP, STEP)
    mapped = (a != NODATA).sum(axis=(1, 3))
    wet = (a == 1).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mapped > 0, wet / mapped, np.nan), small


def maps_figure(args, outline: np.ndarray) -> None:
    n = len(args.dates)
    summed = set(pd.read_csv(args.reports / "water_km2.csv").method)  # only complete map sets
    shown_methods = [m for m in MAP_METHODS if m in summed]
    rows = len(shown_methods)
    fig, axes = plt.subplots(rows, n, figsize=(4.2 * n, 4.5 * rows), squeeze=False)
    # fixed margins (no layout engine): the maps keep their shape and the colour bar its own axis
    fig.subplots_adjust(left=0.07, right=0.87, top=0.93, bottom=0.05, wspace=0.06, hspace=0.06)
    for i, method in enumerate(shown_methods):
        for j, date in enumerate(args.dates):
            tif, band = water_band(args.maps, date, method)
            share, small = water_share(tif, band)
            ax = axes[i, j]
            left, top = small.c, small.f
            right, bottom = left + small.a * share.shape[1], top + small.e * share.shape[0]
            image = ax.imshow(share, cmap=SHARE_CMAP, vmin=0, vmax=1, interpolation="nearest",
                              extent=(left, right, bottom, top))  # fmt: skip
            ax.plot(outline[:, 0], outline[:, 1], color="#222222", lw=0.8)
            for name, (lon, lat) in TOWNS.items():
                ax.plot(lon, lat, marker="o", ms=4, color="white", mec="black", mew=0.8)
                ax.annotate(name, (lon, lat), xytext=(5, 4), textcoords="offset points",
                            fontsize=8, bbox={"fc": "white", "ec": "none", "alpha": 0.8,
                                              "pad": 1})  # fmt: skip
            ax.set_aspect(1 / np.cos(np.radians(27.2)))
            ax.grid(False)
            ax.tick_params(labelsize=8)
            if i == 0:
                ax.set_title(DATE_STYLE[date][1], fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(f"{METHOD_NAMES[method]}\nLatitude (degrees north)", fontsize=9)
            else:
                ax.set_yticklabels([])
            if i == rows - 1:
                ax.set_xlabel("Longitude (degrees east)", fontsize=8)
            else:
                ax.set_xticklabels([])
    bar = fig.colorbar(image, cax=fig.add_axes((0.89, 0.35, 0.012, 0.3)))
    bar.set_label("Share of 10 m pixels mapped as water in each 80 m block")
    fig.suptitle("Water mapped in the Sindh study area, before and during the 2022 flood",
                 x=0.01, y=0.985, ha="left", fontsize=12, fontweight="bold")  # fmt: skip
    note = ("Contains modified Copernicus Sentinel data 2022. Water includes rivers and lakes.\n"
            "Thresholds and U-Net fixed before any Sindh map was made "
            "(reports/sindh/frozen_settings.json)")  # fmt: skip
    if "terramind_final" in shown_methods:
        note += "; TerraMind fixed before its first map (frozen_settings_terramind.json)"
    fig.text(0.01, 0.0, note + ".", va="top", fontsize=8, color="#444444")
    fig.savefig(args.figures / "sindh_water_maps.png")
    plt.close(fig)


def km2_figure(args) -> None:
    water = pd.read_csv(args.reports / "water_km2.csv").query("zone == 'Study area'")
    new = pd.read_csv(args.reports / "new_water_km2.csv").query("zone == 'Study area'")
    methods = [m for m in METHOD_NAMES if m in set(water.method)]
    y = np.arange(len(methods))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for date in args.dates:
        colour, role = DATE_STYLE[date]
        rows = water[water.date == date].set_index("method").loc[methods]
        left.plot(rows.water_km2, y, "o", ms=8, color=colour, mec="white", mew=1, label=role)
        if date in set(new.date):
            rows = new[new.date == date].set_index("method").loc[methods]
            right.plot(rows.new_water_km2, y, "o", ms=8, color=colour, mec="white", mew=1)
    left.set_yticks(y, [METHOD_NAMES[m] for m in methods])
    area = water.mapped_km2.max()
    left.set_xlabel(f"Water (km²) in the {area:,.0f} km² mapped")
    left.set_title("Water on each date", loc="left", fontsize=11)
    right.set_xlabel("Water on the date that was dry on 26 May (km²)")
    right.set_title("New water against 26 May", loc="left", fontsize=11)
    for ax in (left, right):
        ax.set_xlim(left=0)
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(top=0.78, wspace=0.08)
    fig.suptitle("Sindh study area: water area by method and date", x=0.01, y=0.99, ha="left",
                 fontsize=12, fontweight="bold")  # fmt: skip
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=len(args.dates),
               frameon=False, fontsize=9)  # fmt: skip
    fig.text(0.01, -0.03, "Data: reports/sindh/water_km2.csv and new_water_km2.csv. Areas on "
             "the WGS84 ellipsoid.", va="top", fontsize=8, color="#444444")  # fmt: skip
    fig.savefig(args.figures / "sindh_water_km2.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    args = parser.parse_args()
    use_style()
    feature = json.loads(args.study_area.read_text(encoding="utf-8"))["features"][0]
    outline = np.asarray(shape(feature["geometry"]).exterior.coords)
    args.figures.mkdir(parents=True, exist_ok=True)
    maps_figure(args, outline)
    km2_figure(args)
    print(f"Saved {args.figures / 'sindh_water_maps.png'} and sindh_water_km2.png")


if __name__ == "__main__":
    main()

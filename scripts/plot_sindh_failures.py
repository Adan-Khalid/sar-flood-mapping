"""Failure cases on Sindh: the 5 km window that shows each kind of error most, picked by rule.

The study area is cut into windows of 512 x 512 pixels (about 5 km). For each kind of error
below, the window with the largest area of it is drawn at full 10 m resolution; nothing is
picked by eye.

  A  dry ground called water before the monsoon: U-Net water on 26 May where the experts
     mark dry ground even on 11 Sep
  B  flood TerraMind misses but the U-Net finds, 11 Sep
  C  water every method misses (Lee threshold, U-Net and TerraMind all dry), 11 Sep
  D  dry ground every method calls water, 11 Sep

Each row shows VH on the case's date, the expert outlines, and the Lee threshold, U-Net and
TerraMind maps coloured by agreement with the outlines (the 26 May row compares a May map with
outlines of 11 Sep, so there "missed water" means ground that flooded later).

Outputs: reports/figures/sindh_failure_cases.png, reports/sindh/failure_cases.csv

Usage:
    uv run python -I scripts/plot_sindh_failures.py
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
from rasterio.windows import Window

from sarflood.area import row_pixel_areas_m2
from sarflood.sindh import water_band
from sarflood.viz import add_scalebar, use_style

WIN = 512
NODATA = 255
DRY, PERMANENT, FLOOD = 0, 1, 2
METHODS = {"vh_tuned_lee": "Lee threshold", "unet_final": "U-Net", "terramind_final": "TerraMind"}
CLASSES = [("Maps: dry in both", "#EDEDED"), ("Maps: water in both", "#0072B2"),
           ("Maps: water, outlines dry", "#D55E00"), ("Maps: missed water", "#F0E442"),
           ("No data", "#FFFFFF")]  # fmt: skip
LABEL_CLASSES = [("Outlines: dry", "#EDEDED"), ("Outlines: permanent water", "#56B4E9"),
                 ("Outlines: flood", "#0072B2"), ("Outside the outlines", "#FFFFFF")]  # fmt: skip
CASES = {
    "A": ("2022-05-26", "Dry ground called water before the monsoon (26 May)"),
    "B": ("2022-09-11", "Flood TerraMind misses but the U-Net finds (11 Sep)"),
    "C": ("2022-09-11", "Water every method misses (11 Sep)"),
    "D": ("2022-09-11", "Dry ground every method calls water (11 Sep)"),
}


def read_maps(args, date: str, window: Window) -> dict[str, np.ndarray]:
    out = {}
    for method in METHODS:
        path, band = water_band(args.maps, date, method)
        with rasterio.open(path) as src:
            out[method] = src.read(band, window=window)
    return out


def find_windows(args) -> pd.DataFrame:
    """Area (km²) of each error kind in every 512-pixel window; one row per window."""
    with rasterio.open(args.labels) as lab:
        height, width, transform = lab.height, lab.width, lab.transform
    row_km2 = row_pixel_areas_m2(transform, height) / 1e6
    rows = []
    for r0 in range(0, height, WIN):
        h = min(WIN, height - r0)
        strip = Window(0, r0, width, h)
        with rasterio.open(args.labels) as lab:
            label = lab.read(1, window=strip)
        may = read_maps(args, "2022-05-26", strip)
        sep = read_maps(args, "2022-09-11", strip)
        area = np.broadcast_to(row_km2[r0 : r0 + h, None], label.shape)
        wet = (label == PERMANENT) | (label == FLOOD)
        kinds = {
            "A": (may["unet_final"] == 1) & (label == DRY),
            "B": (label == FLOOD) & (sep["terramind_final"] == 0) & (sep["unet_final"] == 1),
            "C": wet & np.all([sep[m] == 0 for m in METHODS], axis=0),
            "D": (label == DRY) & np.all([sep[m] == 1 for m in METHODS], axis=0),
        }
        labelled = label != NODATA
        for c0 in range(0, width, WIN):
            sl = np.s_[:, c0 : c0 + WIN]
            row = {"row": r0, "col": c0, "labelled_km2": float(area[sl][labelled[sl]].sum())}
            for k, mask in kinds.items():
                row[k] = float(area[sl][mask[sl]].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def dark_before(args, case: str, row: int, col: int) -> float:
    """Share of the case's error pixels that the Lee threshold already called water on 26 May.

    The experts drew their outlines with two pre-flood images beside the flood image, so ground
    that was dark before the flood too is not flood for them; this shows how much of an error
    lies on such ground.
    """
    window = Window(col, row, WIN, WIN)
    with rasterio.open(args.labels) as lab:
        label = lab.read(1, window=window)
    may = read_maps(args, "2022-05-26", window)
    sep = read_maps(args, "2022-09-11", window)
    wet = (label == PERMANENT) | (label == FLOOD)
    error = {
        "A": (may["unet_final"] == 1) & (label == DRY),
        "B": (label == FLOOD) & (sep["terramind_final"] == 0) & (sep["unet_final"] == 1),
        "C": wet & np.all([sep[m] == 0 for m in METHODS], axis=0),
        "D": (label == DRY) & np.all([sep[m] == 1 for m in METHODS], axis=0),
    }[case]
    return float((error & (may["vh_tuned_lee"] == 1)).sum() / max(error.sum(), 1))


def agreement(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    wet = (label == PERMANENT) | (label == FLOOD)
    out = np.full(label.shape, 4, dtype="uint8")  # no data
    ok = (label != NODATA) & (pred != NODATA)
    out[ok & ~wet & (pred == 0)] = 0
    out[ok & wet & (pred == 1)] = 1
    out[ok & ~wet & (pred == 1)] = 2
    out[ok & wet & (pred == 0)] = 3
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--scenes", type=Path, default=Path("data/interim/sentinel1"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/sindh/kurosiwo_labels.tif"))  # fmt: skip
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    use_style()

    table = find_windows(args)
    full = table[table["labelled_km2"] > 0.9 * table["labelled_km2"].max()]  # whole windows
    picks = []
    with rasterio.open(args.labels) as lab:
        transform = lab.transform
    for case, (date, title) in CASES.items():
        best = full.loc[full[case].idxmax()]
        r, c = int(best["row"]), int(best["col"])
        lon, lat = transform * (c + WIN / 2, r + WIN / 2)
        dark = round(dark_before(args, case, r, c), 3)
        picks.append({"case": case, "date": date, "what": title, "row": r, "col": c,
                      "centre_lon": round(lon, 4), "centre_lat": round(lat, 4),
                      "error_km2": round(best[case], 2),
                      "window_km2": round(best["labelled_km2"], 2),
                      "error_dark_on_26may_share": dark})  # fmt: skip
    picks = pd.DataFrame(picks)
    (args.reports / "sindh").mkdir(parents=True, exist_ok=True)
    picks.to_csv(args.reports / "sindh" / "failure_cases.csv", index=False)

    ncol = 2 + len(METHODS)
    fig, axes = plt.subplots(len(CASES), ncol, figsize=(2.3 * ncol, 3.0 * len(CASES)))
    pixel_m = abs(transform.e) * 111_320  # metres per pixel north-south, for the scale bar
    agree_cmap = ListedColormap([c for _, c in CLASSES])
    label_cmap = ListedColormap([c for _, c in LABEL_CLASSES])
    for i, pick in picks.iterrows():
        window = Window(pick["col"], pick["row"], WIN, WIN)
        with rasterio.open(args.scenes / f"{pick['date']}_sigma0_db.tif") as src:
            band = list(src.descriptions).index("Sigma0_VH_db") + 1
            vh = src.read(band, window=window, masked=True).astype("float32").filled(np.nan)
        with rasterio.open(args.labels) as lab:
            label = lab.read(1, window=window)
        maps = read_maps(args, pick["date"], window)
        row_axes = axes[i]
        row_axes[0].imshow(vh, cmap="gray", vmin=-30, vmax=-5, interpolation="nearest")
        shown_label = np.where(label == NODATA, 3, label)
        row_axes[1].imshow(shown_label, cmap=label_cmap, vmin=-0.5, vmax=3.5,
                           interpolation="nearest")  # fmt: skip
        for j, method in enumerate(METHODS, start=2):
            row_axes[j].imshow(agreement(maps[method], label), cmap=agree_cmap, vmin=-0.5,
                               vmax=len(CLASSES) - 0.5, interpolation="nearest")  # fmt: skip
        titles = [f"VH, {pick['date'][8:]} {'May' if pick['date'][5:7] == '05' else 'Sep'}",
                  "Expert outlines (11 Sep)", *METHODS.values()]  # fmt: skip
        for ax, t in zip(row_axes, titles, strict=True):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(t, fontsize=8, loc="left")
            for spine in ax.spines.values():  # a thin frame on all four sides
                spine.set_visible(True)
                spine.set_linewidth(0.5)
                spine.set_color("#888888")
        row_axes[0].set_ylabel(f"{pick['centre_lat']:.2f} N\n{pick['centre_lon']:.2f} E",
                               fontsize=8)  # fmt: skip
        header = f"{pick['case']}. {pick['what']}"
        row_axes[0].text(0.0, 1.22, header, transform=row_axes[0].transAxes, fontsize=9,
                         fontweight="bold")  # fmt: skip
        add_scalebar(row_axes[0], pixel_m, 1000, "1 km")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.87, bottom=0.03, wspace=0.05, hspace=0.36)
    fig.suptitle("Sindh 2022: where the maps go wrong (windows of about 5 km, picked by rule)",
                 x=0.01, y=0.985, ha="left", fontsize=12, fontweight="bold")  # fmt: skip
    handles = [Patch(fc=c, ec="#999999", lw=0.5, label=n) for n, c in LABEL_CLASSES[1:3]]
    handles += [Patch(fc=c, ec="#999999", lw=0.5, label=n) for n, c in CLASSES[:4]]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.962), ncol=3,
               frameon=False, fontsize=8)  # fmt: skip
    fig.text(0.01, 0.0, "Contains modified Copernicus Sentinel data 2022. Outlines: Kuro Siwo "
             "(Bountos et al. 2024). Each window is the one with the largest area of its error "
             "(reports/sindh/failure_cases.csv).", va="top", fontsize=7.5,
             color="#444444")  # fmt: skip
    out = args.reports / "figures" / "sindh_failure_cases.png"
    fig.savefig(out)
    print(picks.to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

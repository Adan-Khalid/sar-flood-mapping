"""Check that the SNAP outputs of all dates line up, and look at them before any flood mapping.

For each date in data/interim/sentinel1/<date>_sigma0_db.tif (written by scripts/run_snap.py):
  - same coordinate system, pixel grid, size, band names and no-data value as the first date
    (so before and after images can be compared pixel for pixel without resampling)
  - share of the study-area polygon with data, and VH and VV percentiles inside it
Writes reports/snap/stack_check.csv and reports/figures/sindh_vh_by_date.png (VH on one grey
scale for every date, the study area, two towns, and the VH histograms inside the study area).
Each file is read once, in strips. Statistics and histograms use every STEP-th pixel (single
pixels, so speckle stays in); the maps average the power of STEP x STEP blocks in linear units
and then convert to dB (80 m, multilooked), so the near-zero pixels left by thermal noise removal
count as almost no power instead of pulling the block down by tens of dB.

Usage:
    uv run python -I scripts/check_sindh_stack.py --dates 2022-05-26 2022-08-30 2022-09-11
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from shapely.geometry import shape

from sarflood.viz import use_style

STEP = 8
BANDS = ("Sigma0_VH_db", "Sigma0_VV_db")
DATE_STYLE = {  # colour and role of each date; Okabe-Ito, checked for colour-blind separation
    "2022-05-26": ("#E69F00", "26 May (before the monsoon)"),
    "2022-08-30": ("#0072B2", "30 Aug (flood peak)"),
    "2022-09-11": ("#CC79A7", "11 Sep (expert outlines)"),
}
TOWNS = {"Larkana": (68.21015, 27.55648), "Dadu": (67.7805, 26.72748)}
VH_RANGE = (-28.0, -8.0)  # grey scale for the maps, dB


def block_mean_db(db: np.ndarray, step: int) -> np.ndarray:
    """Mean power of step x step blocks, in dB; NaN pixels are left out, all-NaN blocks are NaN.

    The input height and width must be multiples of step.
    """
    h, w = db.shape[0] // step, db.shape[1] // step
    power = (10.0 ** (db.astype("float64") / 10.0)).reshape(h, step, w, step)
    valid = np.isfinite(power)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, power, 0.0).sum(axis=(1, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, 10.0 * np.log10(total / count), np.nan).astype("float32")


def read_small(tif: Path) -> tuple[dict, np.ndarray, np.ndarray, rasterio.Affine]:
    """Grid description, every STEP-th pixel of both bands, and the VH block means.

    Both arrays are on the same 1/STEP grid (no-data as NaN); the last rows and columns that
    do not fill a whole block are left out.
    """
    with rasterio.open(tif) as src:
        grid = {
            "crs": src.crs.to_string(),
            "transform": tuple(round(v, 12) for v in src.transform[:6]),
            "width": src.width,
            "height": src.height,
            "bands": tuple(src.descriptions),
            "nodata": src.nodata,
        }
        h, w = src.height // STEP, src.width // STEP
        sample = np.full((src.count, h, w), np.nan, dtype="float32")
        vh_mean = np.full((h, w), np.nan, dtype="float32")
        strip = 128  # blocks per strip: 1024 rows, about 126 MB for both bands
        for b0 in range(0, h, strip):
            nb = min(strip, h - b0)
            window = Window(0, b0 * STEP, w * STEP, nb * STEP)
            data = src.read(window=window, masked=True).astype("float32").filled(np.nan)
            sample[:, b0 : b0 + nb] = data[:, ::STEP, ::STEP]
            vh_mean[b0 : b0 + nb] = block_mean_db(data[0], STEP)
        small = src.transform * src.transform.scale(STEP, STEP)
    return grid, sample, vh_mean, small


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--folder", type=Path, default=Path("data/interim/sentinel1"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    parser.add_argument("--table", type=Path, default=Path("reports/snap/stack_check.csv"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/sindh_vh_by_date.png"))
    args = parser.parse_args()

    feature = json.loads(args.study_area.read_text(encoding="utf-8"))["features"][0]
    polygon = shape(feature["geometry"])
    first_grid, rows, images = None, [], {}
    for date in args.dates:
        grid, data, vh_mean, small = read_small(args.folder / f"{date}_sigma0_db.tif")
        if grid["bands"] != BANDS or grid["nodata"] != 0.0:
            raise SystemExit(f"{date}: bands {grid['bands']}, no-data {grid['nodata']}; "
                             "run scripts/run_snap.py on it again")  # fmt: skip
        if first_grid is None:
            first_grid = grid
        same = {k: grid[k] == first_grid[k] for k in ("crs", "transform", "width", "height")}
        inside = ~geometry_mask([polygon], out_shape=data.shape[1:], transform=small)
        row = {"date": date, **{f"same_{k}": v for k, v in same.items()}}
        row["study_area_with_data"] = round(float(np.isfinite(data[0][inside]).mean()), 4)
        for name, band in zip(BANDS, data, strict=True):
            values = band[inside & np.isfinite(band)]
            short = name.split("_")[1].lower()
            for q in (1, 5, 50, 95, 99):
                row[f"{short}_p{q}_db"] = round(float(np.percentile(values, q)), 2)
            # Thermal-noise removal leaves some pixels with almost no signal (far below -50 dB)
            row[f"{short}_below_minus50db_share"] = round(float((values < -50).mean()), 4)
        rows.append(row)
        images[date] = (data[0], vh_mean, inside, small)
    table = pd.DataFrame(rows)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table, index=False)
    print(table.T.to_string(header=False))
    if not table.filter(like="same_").all().all():
        raise SystemExit("the dates are not on the same grid")

    use_style()
    n = len(args.dates)
    fig = plt.figure(figsize=(4.2 * n, 8.4))
    grid_spec = fig.add_gridspec(2, n, height_ratios=(2.2, 1.0), hspace=0.28, wspace=0.08)
    lon_lat = np.asarray(polygon.exterior.coords)
    for i, date in enumerate(args.dates):
        _, vh_mean, inside, small = images[date]
        ax = fig.add_subplot(grid_spec[0, i])
        left, top = small.c, small.f
        right, bottom = left + small.a * vh_mean.shape[1], top + small.e * vh_mean.shape[0]
        shown = np.where(inside, vh_mean, np.nan)
        ax.imshow(shown, cmap="gray", vmin=VH_RANGE[0], vmax=VH_RANGE[1],
                  extent=(left, right, bottom, top), interpolation="nearest")  # fmt: skip
        ax.plot(lon_lat[:, 0], lon_lat[:, 1], color="#222222", lw=0.8)
        for name, (lon, lat) in TOWNS.items():
            ax.plot(lon, lat, marker="o", ms=4, color="white", mec="black", mew=0.8)
            ax.annotate(name, (lon, lat), xytext=(5, 4), textcoords="offset points", fontsize=8,
                        bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1})  # fmt: skip
        colour, role = DATE_STYLE.get(date, ("#000000", date))
        ax.set_title(role, fontsize=10, loc="left")
        ax.set_aspect(1 / np.cos(np.radians(27.2)))  # metres-true look at this latitude
        ax.grid(False)
        ax.tick_params(labelsize=8)
        if i:
            ax.set_yticklabels([])
        ax.set_xlabel("Longitude (degrees east)", fontsize=8)
    fig.axes[0].set_ylabel("Latitude (degrees north)", fontsize=8)

    hist = fig.add_subplot(grid_spec[1, :])
    bins = np.arange(-40, 0.25, 0.25)
    for date in args.dates:
        vh, _, inside, _ = images[date]
        values = vh[inside & np.isfinite(vh)]
        counts, _ = np.histogram(values, bins=bins)
        share = 100 * counts / len(values)
        colour, role = DATE_STYLE.get(date, ("#000000", date))
        hist.plot(bins[:-1] + 0.125, share, color=colour, lw=2, label=role)
    hist.set_xlim(-35, -5)
    hist.set_xlabel("VH backscatter (dB) of single pixels, study area only")
    hist.set_ylabel("Share of pixels per 0.25 dB (%)")
    hist.legend(loc="upper right")
    fig.suptitle(
        "Sentinel-1 VH over the Sindh study area, processed in SNAP (one 10 m grid for all dates)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(0.01, 0.005, "Contains modified Copernicus Sentinel data 2022. Maps: mean power of "
             "8 x 8 pixels (80 m); histogram: every 8th pixel. Dark = smooth surfaces such as "
             "open water.", fontsize=8, color="#444444")  # fmt: skip
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure)
    print(f"Saved {args.figure}")


if __name__ == "__main__":
    main()

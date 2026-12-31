"""Cut the small Sindh sample that scripts/demo.py runs on, so the demo needs no download.

The sample is one 1,024 x 1,024 pixel block (about 10 km) of the 11 Sep 2022 scene. It is
picked by rule, not by eye: among the blocks that lie completely inside the study area and hold
at least 10 % water in the expert outlines, the one whose all-water IoU is closest to the score
of the whole study area for the three methods shown (smallest largest difference).

Outputs in data/sample/ (small enough for git):
  sindh_2022-09-11_radar.tif    VV and VH in hundredths of a dB (int16, no data -32768)
  sindh_2022-09-11_maps.tif     water maps cut from the full run: Lee threshold, U-Net, TerraMind
  sindh_2022-09-11_outlines.tif expert outlines (Kuro Siwo): 0 dry, 1 permanent water, 2 flood
  sample.json                   which block, and its scores next to the whole study area's

Usage:
    uv run python -I scripts/make_sample.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from sarflood.metrics import confusion, scores
from sarflood.scene import tiles
from sarflood.sindh import water_band

DATE = "2022-09-11"
METHODS = ("vh_tuned_lee", "unet_final", "terramind_final")
BLOCK = 1024
NODATA = 255
RADAR_NODATA = -32768
MIN_WATER_SHARE = 0.10


def block_ious(maps: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """All-water IoU of each map (first axis) against the outlines."""
    truth = labels > 0
    out = []
    for water in maps:
        counts = confusion(water == 1, truth, water != NODATA)
        out.append(scores(**counts)["iou"])
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--radar", type=Path, default=Path("data/interim/sentinel1"))
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    args = parser.parse_args()

    table = pd.read_csv(args.reports / "scores.csv").query(
        "date == @DATE and scheme == 'all_water' and zone == 'Study area'"
    )
    whole = table.set_index("method").iou.loc[list(METHODS)].to_numpy()

    files = [water_band(args.maps, DATE, m) for m in METHODS]
    best = None
    with rasterio.open(args.maps / "kurosiwo_labels.tif") as lab:
        sources = [rasterio.open(path) for path, _ in files]
        for tile in tiles(lab.height, lab.width, BLOCK, 0):
            if tile.core.width < BLOCK or tile.core.height < BLOCK:
                continue
            labels = lab.read(1, window=tile.core)
            if (labels == NODATA).any() or (labels > 0).mean() < MIN_WATER_SHARE:
                continue
            maps = np.stack(
                [s.read(b, window=tile.core) for s, (_, b) in zip(sources, files, strict=True)]
            )
            gap = float(np.abs(block_ious(maps, labels) - whole).max())
            if best is None or gap < best[0]:
                best = (gap, tile.core, labels, maps)
        for s in sources:
            s.close()
        gap, window, labels, maps = best
        transform, crs = lab.window_transform(window), lab.crs

    with rasterio.open(args.radar / f"{DATE}_sigma0_db.tif") as src:
        order = [src.descriptions.index(f"Sigma0_{p}_db") + 1 for p in ("VV", "VH")]
        db = src.read(order, window=window).astype("float64")
        db[db == src.nodata] = np.nan
    radar = np.where(np.isfinite(db), np.rint(db * 100), RADAR_NODATA).astype("int16")

    args.out.mkdir(parents=True, exist_ok=True)
    grid = {"driver": "GTiff", "height": BLOCK, "width": BLOCK, "crs": crs,
            "transform": transform, "compress": "deflate", "predictor": 2, "zlevel": 9}  # fmt: skip
    layers = {
        "radar": (radar, ("VV_db_x100", "VH_db_x100"), RADAR_NODATA),
        "maps": (maps, METHODS, NODATA),
        "outlines": (labels[None], ("0 dry, 1 permanent water, 2 flood",), NODATA),
    }
    for name, (data, bands, nodata) in layers.items():
        path = args.out / f"sindh_{DATE}_{name}.tif"
        with rasterio.open(
            path, "w", count=len(data), dtype=data.dtype, nodata=nodata, **grid
        ) as d:
            d.write(data)
            d.descriptions = bands
        print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")

    ious = block_ious(maps, labels)
    summary = {
        "made_by": "scripts/make_sample.py",
        "date": DATE,
        "rule": f"block of {BLOCK} x {BLOCK} pixels inside the study area with at least "
        f"{MIN_WATER_SHARE:.0%} outlined water whose IoU is closest to the study area's",
        "row_off": int(window.row_off),
        "col_off": int(window.col_off),
        "bounds_lon_lat": [round(v, 5) for v in rasterio.transform.array_bounds(BLOCK, BLOCK,
                                                                                transform)],
        "outlined_water_share": round(float((labels > 0).mean()), 4),
        "all_water_iou": {
            m: {"sample": round(float(a), 4), "study_area": round(float(b), 4)}
            for m, a, b in zip(METHODS, ious, whole, strict=True)
        },
    }  # fmt: skip
    (args.out / "sample.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

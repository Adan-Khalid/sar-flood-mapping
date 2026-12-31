"""Compare my Lee filter with SNAP's on the same subset of a Sindh scene (pass mark: D27).

Steps:
1. Cut a 2,048 x 2,048 pixel subset from the middle of the 30 Aug 2022 VH image (SNAP output
   in dB) and write it as linear power to data/interim/lee_check/vh_linear.tif (no data 0).
2. Run SNAP's Speckle-Filter on it with gpt: Lee, 7 x 7, ENL 4.4, ENL estimate off.
3. Run sarflood.speckle.lee_filter on the same array with the same settings.
4. Compare both in dB: on "full-window" pixels (at least 3 pixels from the subset edge and from
   any missing pixel), which carry the pass mark, and on all valid pixels. A control row
   compares SNAP's output with the unfiltered input, to show the filter really ran.

Outputs: reports/speckle/lee_vs_snap.csv (one row per pixel set) and lee_vs_snap.json
(settings, pass mark, result, gpt version line).

Usage:
    uv run python -I scripts/check_lee_vs_snap.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import binary_dilation

from sarflood.speckle import db_to_linear, lee_filter, linear_to_db

SIZE, ENL, SUBSET = 7, 4.4, 2048
PASS_MEDIAN_DB, PASS_P99_DB = 0.01, 0.1  # fixed in docs/DECISIONS.md D27 before the run


def find_gpt() -> str:
    for cand in (os.environ.get("SNAP_GPT"), str(Path.home() / "esa-snap" / "bin" / "gpt.exe"),
                 r"C:\Program Files\esa-snap\bin\gpt.exe"):  # fmt: skip
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("SNAP gpt not found; set SNAP_GPT to the full path of gpt")


def stats(diff: np.ndarray) -> dict:
    a = np.abs(diff)
    return {"pixels": int(a.size), "median_abs_db": float(np.median(a)),
            "p99_abs_db": float(np.percentile(a, 99)), "max_abs_db": float(a.max()),
            "mean_db": float(diff.mean()),
            "share_within_0p01_db": float((a < 0.01).mean())}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    scene = Path("data/interim/sentinel1/2022-08-30_sigma0_db.tif")
    parser.add_argument("--scene", type=Path, default=scene)
    parser.add_argument("--work", type=Path, default=Path("data/interim/lee_check"))
    parser.add_argument("--reports", type=Path, default=Path("reports/speckle"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)

    with rasterio.open(args.scene) as src:
        band = list(src.descriptions).index("Sigma0_VH_db") + 1
        r0, c0 = (src.height - SUBSET) // 2, (src.width - SUBSET) // 2
        window = Window(c0, r0, SUBSET, SUBSET)
        vh_db = src.read(band, window=window, masked=True).astype("float64").filled(np.nan)
        profile = {"driver": "GTiff", "height": SUBSET, "width": SUBSET, "count": 1,
                   "dtype": "float32", "crs": src.crs, "nodata": 0.0,
                   "transform": src.window_transform(window)}  # fmt: skip
    linear = db_to_linear(vh_db)  # NaN stays NaN
    subset_path = args.work / "vh_linear.tif"
    with rasterio.open(subset_path, "w", **profile) as dst:
        dst.write(np.nan_to_num(linear, nan=0.0).astype("float32"), 1)

    gpt = find_gpt()
    snap_path = args.work / "vh_linear_snap_lee.tif"
    cmd = [gpt, "Speckle-Filter", "-Pfilter=Lee", f"-PfilterSizeX={SIZE}",
           f"-PfilterSizeY={SIZE}", "-PestimateENL=false", f"-Penl={ENL}", "-f", "GeoTIFF",
           "-t", str(snap_path), str(subset_path)]  # fmt: skip
    run = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if run.returncode != 0 or not snap_path.is_file():
        tail = f"{run.stdout[-2000:]}\n{run.stderr[-2000:]}"
        raise SystemExit(f"gpt failed ({run.returncode}):\n{tail}")
    with rasterio.open(snap_path) as res:
        snap = res.read(1).astype("float64")
    snap[snap <= 0] = np.nan  # SNAP writes no data as 0
    mine = lee_filter(linear.astype("float32").astype("float64"), size=SIZE, enl=ENL)

    valid = np.isfinite(linear) & np.isfinite(snap) & np.isfinite(mine)
    r = SIZE // 2
    # pixels whose 7 x 7 window holds a missing pixel
    near_gap = binary_dilation(~np.isfinite(linear), structure=np.ones((SIZE, SIZE)))
    edge = np.ones_like(valid)
    edge[r:-r, r:-r] = False
    full = valid & ~near_gap & ~edge
    diff = linear_to_db(snap) - linear_to_db(mine)
    # control: if SNAP had returned its input unfiltered, this row would be near zero too
    control = linear_to_db(snap) - linear_to_db(linear)
    rows = [{"pixel_set": "full window (pass mark)", **stats(diff[full])},
            {"pixel_set": "all valid", **stats(diff[valid])},
            {"pixel_set": "control: SNAP output vs unfiltered input",
             **stats(control[full])}]  # fmt: skip
    table = pd.DataFrame(rows)
    table.round(6).to_csv(args.reports / "lee_vs_snap.csv", index=False)
    passed = rows[0]["median_abs_db"] < PASS_MEDIAN_DB and rows[0]["p99_abs_db"] < PASS_P99_DB
    version = subprocess.run([gpt, "--diag"], capture_output=True, text=True, check=False)
    version_line = next((ln.strip() for ln in version.stdout.splitlines()
                         if "SNAP Release" in ln or "Version" in ln), "")  # fmt: skip
    summary = {"scene": args.scene.as_posix(), "band": "Sigma0_VH_db",
               "window_row_col": [r0, c0], "size_px": SUBSET, "filter": "Lee",
               "window": SIZE, "enl": ENL, "snap_estimate_enl": False,
               "pass_mark": {"median_abs_db_below": PASS_MEDIAN_DB,
                             "p99_abs_db_below": PASS_P99_DB},
               "passed": bool(passed), "gpt": version_line,
               "valid_share": float(np.isfinite(linear).mean())}  # fmt: skip
    (args.reports / "lee_vs_snap.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(table.round(5).to_string(index=False))
    print(f"pass mark (D27): {'passed' if passed else 'NOT passed'}")


if __name__ == "__main__":
    main()

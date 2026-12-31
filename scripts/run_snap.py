"""Run the SNAP graph on downloaded Sentinel-1 scenes and check what it wrote.

For each date: find the scene zip in data/raw/sentinel1/, run snap/s1_grd_to_db.xml with SNAP's
command-line tool gpt, cut to the study-area box (configs/study_area.geojson), and write
data/interim/sentinel1/<date>_sigma0_db.tif (band 1 VH, band 2 VV, backscatter in dB, 10 m, WGS84,
no-data 0; names and no-data copied from SNAP's own header into the GeoTIFF tags). The full
gpt log stays next to it (it contains local paths); a short check report goes to
reports/snap/<date>.json: run time, size, pixel grid, share of the box with data, and dB
percentiles per band.

gpt is found from the SNAP_GPT environment variable, then the PATH, then the usual install
folders.

Usage:
    uv run python -I scripts/run_snap.py --dates 2022-05-26 2022-08-30 2022-09-11
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

GRAPH = Path("snap/s1_grd_to_db.xml")
PIXEL_DEG = 8.983152841195215e-05  # 10 m at the equator, as set in the graph
CHECK_STEP = 4  # read every 4th pixel for the summary statistics


def find_gpt() -> str:
    candidates = [
        os.environ.get("SNAP_GPT"),
        shutil.which("gpt"),
        str(Path.home() / "esa-snap" / "bin" / "gpt.exe"),
        str(Path.home() / "esa-snap" / "bin" / "gpt"),
        r"C:\Program Files\esa-snap\bin\gpt.exe",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    raise SystemExit("SNAP gpt not found; set SNAP_GPT to the full path of gpt")


def box_wkt(study_area: Path) -> tuple[str, list[float]]:
    props = json.loads(study_area.read_text(encoding="utf-8"))["features"][0]["properties"]
    lon0, lat0, lon1, lat1 = props["box_lon_lat"]
    wkt = f"POLYGON(({lon0} {lat0}, {lon1} {lat0}, {lon1} {lat1}, {lon0} {lat1}, {lon0} {lat0}))"
    return wkt, [lon0, lat0, lon1, lat1]


def scene_for(date: str, scenes: Path) -> Path:
    stamp = date.replace("-", "")
    found = sorted(scenes.glob(f"S1?_IW_GRDH_1SDV_{stamp}T*.zip"))
    if len(found) != 1:
        raise SystemExit(f"{date}: expected one verified scene zip in {scenes}, found {len(found)}")
    return found[0]


def label_output(tif: Path) -> None:
    """Copy SNAP's band names and no-data value into the GeoTIFF's own tags.

    SNAP keeps them only in its DIMAP header (embedded in the file), so other tools would see
    unnamed bands (VH comes first, VV second) and treat the no-data value 0 as data.
    """
    with open(tif, "rb") as fh:
        header = fh.read(4_000_000).decode("latin-1")
    names = re.findall(r"<BAND_NAME>([^<]+)</BAND_NAME>", header)
    nodata = set(re.findall(r"<NO_DATA_VALUE>([^<]+)</NO_DATA_VALUE>", header))
    used = set(re.findall(r"<NO_DATA_VALUE_USED>([^<]+)</NO_DATA_VALUE_USED>", header))
    if len(names) != 2 or len(nodata) != 1 or used != {"true"}:
        raise SystemExit(f"{tif.name}: unexpected SNAP header ({names}, {nodata}, {used})")
    with rasterio.open(tif, "r+") as dst:
        if dst.count != len(names):
            raise SystemExit(f"{tif.name}: {dst.count} bands but {len(names)} names")
        dst.nodata = float(nodata.pop())
        for i, name in enumerate(names, start=1):
            dst.set_band_description(i, name)


def check_output(tif: Path) -> dict:
    """Grid, coverage and dB statistics of a SNAP output, read at every CHECK_STEP-th pixel."""
    with rasterio.open(tif) as src:
        t = src.transform
        shape = (src.count, src.height // CHECK_STEP, src.width // CHECK_STEP)
        data = src.read(out_shape=shape, resampling=Resampling.nearest).astype("float64")
        nodata = src.nodata
        names = [d or f"band_{i + 1}" for i, d in enumerate(src.descriptions)]
        info = {
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "dtype": src.dtypes[0],
            "crs": src.crs.to_string() if src.crs else None,
            "pixel_deg": [t.a, -t.e],
            "origin_lon_lat": [t.c, t.f],
            "bounds": [round(v, 6) for v in src.bounds],
            "nodata": nodata,
        }
    # SNAP aligns pixel centres to (0, 0), so the corner is a whole number of pixels plus a half
    # from the origin; every date then shares the same pixel centres.
    cols, rows = t.c / PIXEL_DEG + 0.5, t.f / PIXEL_DEG - 0.5
    info["grid_aligned"] = bool(
        abs(cols - round(cols)) < 1e-3 and abs(rows - round(rows)) < 1e-3 and
        abs(t.a - PIXEL_DEG) < 1e-12 and abs(-t.e - PIXEL_DEG) < 1e-12
    )  # fmt: skip
    info["band_stats"] = {}
    for name, band in zip(names, data, strict=True):
        valid = np.isfinite(band)
        if nodata is not None:
            valid &= band != nodata
        values = band[valid]
        info["band_stats"][name] = {
            "valid_fraction": round(float(valid.mean()), 4),
            **{f"p{q}_db": round(float(np.percentile(values, q)), 2) for q in (1, 5, 50, 95, 99)},
        }
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", required=True, help="scene dates, YYYY-MM-DD")
    parser.add_argument("--scenes", type=Path, default=Path("data/raw/sentinel1"))
    parser.add_argument("--out", type=Path, default=Path("data/interim/sentinel1"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    parser.add_argument("--reports", type=Path, default=Path("reports/snap"))
    parser.add_argument("--force", action="store_true", help="run again even if output exists")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    gpt = find_gpt()
    wkt, box = box_wkt(args.study_area)

    for date in args.dates:
        scene = scene_for(date, args.scenes)
        tif = args.out / f"{date}_sigma0_db.tif"
        log = args.out / f"{date}_gpt.log"
        report_path = args.reports / f"{date}.json"
        minutes = None
        if tif.is_file() and not args.force:
            print(f"{date}: {tif.name} exists, checking only (use --force to run again)")
            if report_path.is_file():  # keep the run time measured when gpt actually ran
                minutes = json.loads(report_path.read_text()).get("gpt_minutes")
        else:
            print(f"{date}: running SNAP on {scene.name} ...", flush=True)
            start = time.perf_counter()
            with open(log, "w", encoding="utf-8") as fh:
                result = subprocess.run(
                    [gpt, str(GRAPH), f"-Pinput={scene}", f"-Poutput={tif}", f"-Paoi={wkt}"],
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            minutes = round((time.perf_counter() - start) / 60, 1)
            if result.returncode != 0 or not tif.is_file():
                raise SystemExit(f"{date}: gpt failed (exit {result.returncode}); see {log}")
            print(f"{date}: SNAP finished in {minutes} min")
        label_output(tif)
        report = {
            "date": date,
            "scene": scene.stem,
            "graph": GRAPH.as_posix(),
            "study_area_box_lon_lat": box,
            "gpt_minutes": minutes,
            "output": f"{args.out.as_posix()}/{tif.name}",
            "output_bytes": tif.stat().st_size,
            **check_output(tif),
        }
        report_path.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

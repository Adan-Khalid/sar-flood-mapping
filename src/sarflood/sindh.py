"""The Sindh study area and its districts on the pixel grid of the SNAP images."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

DISTRICTS = ("Dadu", "Qambar Shahdadkot")  # geoBoundaries ADM2 names (docs/DECISIONS.md D20)


def study_area(path: Path) -> BaseGeometry:
    """The study-area polygon (WGS84 longitude and latitude) from configs/study_area.geojson."""
    return shape(json.loads(path.read_text(encoding="utf-8"))["features"][0]["geometry"])


def district_raster(
    study_area_path: Path, adm2_path: Path, height: int, width: int, transform: Affine
) -> np.ndarray:
    """0 outside the study area, else 1 + the index of the pixel's district in DISTRICTS.

    A pixel belongs to a district if its centre lies inside the district's part of the study
    area (rasterio's default rule).
    """
    area = study_area(study_area_path)
    frame = gpd.read_file(adm2_path).to_crs(4326).set_index("shapeName")
    shapes = [(frame.loc[n].geometry.intersection(area), i + 1) for i, n in enumerate(DISTRICTS)]
    return rasterize(shapes, out_shape=(height, width), transform=transform, dtype="uint8")


# The Sindh water maps come in sets, each with its own files and its own frozen settings, so a
# model added later never changes the maps or settings of an earlier set (docs/DECISIONS.md D25).
MAP_SETS = {
    "main": {
        "methods": (
            "vh_otsu_lee",
            "vh_tuned",
            "vh_tuned_lee",
            "unet_final",
            "unet_final_no_pakistan",
        ),
        "models_dir": "models/unet_resnet34_final",
        "models": {"unet_final": "final.pt", "unet_final_no_pakistan": "final_no_pakistan.pt"},
        "models_key": "unet",
        "thresholds": True,
        "frozen": "frozen_settings.json",
        "water": "{date}_water.tif",
        "probability": "{date}_unet_probability.tif",
        "run": "{date}_run.json",
    },
    "terramind": {
        "methods": ("terramind_final", "terramind_final_no_pakistan"),
        "models_dir": "models/terramind_v1_base_final",
        "models": {
            "terramind_final": "final.pt",
            "terramind_final_no_pakistan": "final_no_pakistan.pt",
        },
        "models_key": "terramind",
        "thresholds": False,
        "frozen": "frozen_settings_terramind.json",
        "water": "{date}_water_terramind.tif",
        "probability": "{date}_terramind_probability.tif",
        "run": "{date}_run_terramind.json",
    },
}


def available_sets(folder: Path, dates: list[str], reports: Path) -> list[str]:
    """Map sets that are complete for every date, in the order of MAP_SETS.

    Complete means the water map exists and so does the run report, which scripts/map_sindh.py
    writes only after the last tile; a map left half-written by an interrupted run is not used.
    """
    return [
        name
        for name, cfg in MAP_SETS.items()
        if all(
            (folder / cfg["water"].format(date=d)).is_file()
            and (reports / cfg["run"].format(date=d)).is_file()
            for d in dates
        )
    ]


def water_band(folder: Path, date: str, method: str) -> tuple[Path, int]:
    """The water map file of a method on a date, and its band number (1-based)."""
    for cfg in MAP_SETS.values():
        if method in cfg["methods"]:
            return folder / cfg["water"].format(date=date), cfg["methods"].index(method) + 1
    raise KeyError(f"no map set has the method {method!r}")

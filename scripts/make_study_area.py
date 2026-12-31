"""Make the Sindh study area: Qambar Shahdadkot and Dadu districts, where every image covers them.

The study area is the part of the two right-bank districts (geoBoundaries ADM2; in that data set
Larkana city lies inside "Qambar Shahdadkot") that lies inside
  - every Sentinel-1 relative orbit 78 scene from May to October 2022 that contains both
    Larkana and Dadu (reports/scenes/sindh_2022_footprints.geojson), so every date has an image
    of every pixel, and
  - the area mapped by the Kuro Siwo expert flood outlines (data/raw/kurosiwo/aoi), so every
    pixel can be scored against them.

Writes configs/study_area.geojson (the polygon, its area in km² and the box SNAP cuts out) and
reports/scenes/study_area_districts.csv (km² of each district inside).

Usage:
    uv run python -I scripts/make_study_area.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, mapping, shape

DISTRICTS = ["Qambar Shahdadkot", "Dadu"]
ANCHORS = {"Larkana": (68.21015, 27.55648), "Dadu": (67.7805, 26.72748)}
EQUAL_AREA = "EPSG:6933"  # WGS 84 / NSIDC EASE-Grid 2.0 Global, equal-area


def km2(geom) -> float:
    return float(gpd.GeoSeries([geom], crs=4326).to_crs(EQUAL_AREA).area.iloc[0] / 1e6)


def main() -> None:
    feats = json.loads(
        Path("reports/scenes/sindh_2022_footprints.geojson").read_text(encoding="utf-8")
    )["features"]
    frames = []
    for f in feats:
        props, outline = f["properties"], shape(f["geometry"])
        if props["relative_orbit"] == 78 and all(
            outline.contains(Point(*xy)) for xy in ANCHORS.values()
        ):
            frames.append((props["date"], outline))
    if not frames:
        raise SystemExit("no orbit-78 scene contains both towns")
    common = frames[0][1]
    for _, outline in frames[1:]:
        common = common.intersection(outline)

    labelled = gpd.read_file("data/raw/kurosiwo/aoi/aoi.shp").to_crs(4326).union_all()
    adm2 = gpd.read_file("data/raw/basemap/geoBoundaries-PAK-ADM2.geojson").to_crs(4326)
    chosen = adm2[adm2.shapeName.isin(DISTRICTS)]
    if sorted(chosen.shapeName) != sorted(DISTRICTS):
        raise SystemExit(f"district names not found: {DISTRICTS}")
    area = chosen.union_all().intersection(common).intersection(labelled)
    if area.geom_type != "Polygon":
        raise SystemExit(f"study area is a {area.geom_type}, expected one polygon")

    lon0, lat0, lon1, lat1 = area.bounds
    box = [  # rounded outward to 0.01 degree; SNAP cuts this box, the polygon masks it later
        math.floor(lon0 * 100) / 100,
        math.floor(lat0 * 100) / 100,
        math.ceil(lon1 * 100) / 100,
        math.ceil(lat1 * 100) / 100,
    ]
    feature = {
        "type": "Feature",
        "properties": {
            "name": "Sindh study area: Qambar Shahdadkot and Dadu districts",
            "area_km2": round(km2(area), 1),
            "box_lon_lat": box,
            "orbit78_scenes_intersected": len(frames),
            "first_date": min(d for d, _ in frames),
            "last_date": max(d for d, _ in frames),
            "made_by": "scripts/make_study_area.py",
        },
        "geometry": mapping(area),
    }
    out = Path("configs/study_area.geojson")
    out.write_text(
        json.dumps({"type": "FeatureCollection", "features": [feature]}, indent=1) + "\n",
        encoding="utf-8",
    )

    rows = []
    for _, d in chosen.iterrows():
        inside = d.geometry.intersection(area)
        rows.append(
            {
                "district": d.shapeName,
                "district_km2": round(km2(d.geometry), 1),
                "inside_study_area_km2": round(km2(inside), 1),
            }
        )
    table = pd.DataFrame(rows)
    table["share"] = (table.inside_study_area_km2 / table.district_km2).round(3)
    table.to_csv("reports/scenes/study_area_districts.csv", index=False)
    print(json.dumps(feature["properties"], indent=1))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

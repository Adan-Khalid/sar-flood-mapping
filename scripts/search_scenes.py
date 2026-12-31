"""List every Sentinel-1 IW GRDH scene over the Sindh study area in 2022 (no account needed).

Queries the Copernicus Data Space catalogue (OData API) and writes:
  reports/scenes/sindh_2022_scenes.csv          one row per scene: name, id, date, orbit, size
  reports/scenes/sindh_2022_footprints.geojson  scene outlines, for the coverage map

Usage:
    uv run python -I scripts/search_scenes.py
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
# Larkana, Dadu and Manchar Lake area (lon/lat, WGS84), wide enough to catch neighbouring frames.
STUDY_BOX = (67.3, 26.0, 68.5, 27.6)


def query(box, start: str, end: str) -> list[dict]:
    w, s, e, n = box
    polygon = f"POLYGON(({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))"
    filt = (
        "Collection/Name eq 'SENTINEL-1' and Attributes/OData.CSC.StringAttribute/any("
        "att:att/Name eq 'productType' and att/OData.CSC.StringAttribute/Value eq 'IW_GRDH_1S')"
        f" and OData.CSC.Intersects(area=geography'SRID=4326;{polygon}')"
        f" and ContentDate/Start gt {start}T00:00:00.000Z"
        f" and ContentDate/Start lt {end}T00:00:00.000Z"
    )
    products, skip = [], 0
    while True:
        params = {
            "$filter": filt,
            "$orderby": "ContentDate/Start asc",
            "$top": "100",
            "$skip": str(skip),
            "$expand": "Attributes",
        }
        url = CATALOGUE + "?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)["value"]
        products += page
        if len(page) < 100:
            return products
        skip += 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2022-05-01")
    parser.add_argument("--end", default="2022-10-31")
    parser.add_argument("--out", type=Path, default=Path("reports/scenes"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, features = [], []
    for p in query(STUDY_BOX, args.start, args.end):
        attrs = {a["Name"]: a.get("Value") for a in p["Attributes"]}
        name = p["Name"].removesuffix(".SAFE")
        row = {
            "name": name,
            "id": p["Id"],
            "date": name[17:21] + "-" + name[21:23] + "-" + name[23:25],
            "start_utc": name[26:32],
            "relative_orbit": attrs.get("relativeOrbitNumber"),
            "direction": attrs.get("orbitDirection"),
            "polarisation": attrs.get("polarisationChannels"),
            "size_gb": round(p["ContentLength"] / 1e9, 2),
            "online": p["Online"],
        }
        rows.append(row)
        features.append({"type": "Feature", "properties": row, "geometry": p["GeoFootprint"]})

    table = pd.DataFrame(rows).sort_values(["date", "start_utc"])
    table.to_csv(args.out / "sindh_2022_scenes.csv", index=False)
    geojson = {"type": "FeatureCollection", "features": features}
    (args.out / "sindh_2022_footprints.geojson").write_text(json.dumps(geojson), encoding="utf-8")
    summary = table.groupby(["relative_orbit", "direction"]).agg(
        scenes=("name", "count"), first=("date", "min"), last=("date", "max")
    )
    print(summary.to_string())
    print(f"{len(table)} scenes written to {args.out}")


if __name__ == "__main__":
    main()

"""Check the area calculation on the Sindh districts three independent ways.

  raster       the method every km² in this project uses: pixels whose centre lies in the
               district, times the exact pixel area on the WGS84 ellipsoid for their row
               (sarflood.area.row_pixel_areas_m2), on the 10 m grid of the SNAP images
  geodesic     the district polygon's area on the WGS84 ellipsoid (pyproj Geod)
  equal_area   the polygon reprojected to an Albers equal-area projection centred on the study
               area, then plain planar area

Pass mark (docs/PROJECT_PLAN.md section 6, set before any area was computed): the raster and
equal-area figures agree within 0.1 % for every district.

Output: reports/sindh/area_check.csv

Usage:
    uv run python -I scripts/check_areas.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from pyproj import Geod

from sarflood.area import row_pixel_areas_m2
from sarflood.sindh import DISTRICTS, district_raster, study_area

ALBERS = "+proj=aea +lat_1=26.6 +lat_2=27.8 +lat_0=27.2 +lon_0=67.9 +datum=WGS84 +units=m"
PASS_PCT = 0.1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    grid = Path("data/interim/sentinel1/2022-09-11_sigma0_db.tif")
    parser.add_argument("--grid", type=Path, default=grid)
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    adm2 = Path("data/raw/basemap/geoBoundaries-PAK-ADM2.geojson")
    parser.add_argument("--adm2", type=Path, default=adm2)
    parser.add_argument("--out", type=Path, default=Path("reports/sindh/area_check.csv"))
    args = parser.parse_args()

    area = study_area(args.study_area)
    frame = gpd.read_file(args.adm2).to_crs(4326).set_index("shapeName")
    shapes = {n: frame.loc[n].geometry.intersection(area) for n in DISTRICTS}
    shapes["Study area"] = area
    with rasterio.open(args.grid) as src:
        h, w, transform = src.height, src.width, src.transform
    zones = district_raster(args.study_area, args.adm2, h, w, transform)
    row_km2 = row_pixel_areas_m2(transform, h) / 1e6
    geod = Geod(ellps="WGS84")
    rows = []
    for name, geom in shapes.items():
        if name == "Study area":
            counts = (zones > 0).sum(axis=1)
        else:
            counts = (zones == DISTRICTS.index(name) + 1).sum(axis=1)
        raster = float((counts * row_km2).sum())
        geodesic = abs(geod.geometry_area_perimeter(geom)[0]) / 1e6
        equal = float(gpd.GeoSeries([geom], crs=4326).to_crs(ALBERS).area.iloc[0]) / 1e6
        rows.append({"zone": name, "raster_km2": raster, "geodesic_km2": geodesic,
                     "equal_area_km2": equal,
                     "raster_vs_equal_area_pct": 100 * (raster - equal) / equal,
                     "geodesic_vs_equal_area_pct": 100 * (geodesic - equal) / equal})  # fmt: skip
    table = pd.DataFrame(rows)
    table["passed"] = table["raster_vs_equal_area_pct"].abs() < PASS_PCT
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

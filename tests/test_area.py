"""Tests for exact pixel areas on the WGS84 ellipsoid."""

import numpy as np
import pytest
from pyproj import Geod
from rasterio.transform import Affine, from_origin

from sarflood.area import cell_area_m2, ellipsoid_area_m2, mask_area_km2, row_pixel_areas_m2

GEOD = Geod(ellps="WGS84")


def test_global_one_degree_grid_adds_up_to_the_ellipsoid():
    lats = np.arange(-90, 90)
    per_band = cell_area_m2(lats, lats + 1, 1.0) * 360
    assert per_band.sum() == pytest.approx(ellipsoid_area_m2(), rel=1e-10)


def test_cell_area_matches_independent_geodesic_polygon():
    # 1 x 1 degree cell over northern Sindh; the parallels are densified so the geodesic
    # polygon follows them closely.
    lon0, lat0 = 68.0, 26.0
    n = 2000
    lons = np.linspace(lon0, lon0 + 1, n)
    ring_lon = np.concatenate([lons, np.full(n, lon0 + 1), lons[::-1], np.full(n, lon0)])
    lats_side = np.linspace(lat0, lat0 + 1, n)
    ring_lat = np.concatenate([np.full(n, lat0), lats_side, np.full(n, lat0 + 1), lats_side[::-1]])
    geodesic, _ = GEOD.polygon_area_perimeter(ring_lon, ring_lat)
    assert cell_area_m2(lat0, lat0 + 1, 1.0) == pytest.approx(abs(geodesic), rel=1e-6)


def test_pixels_narrow_towards_the_pole():
    px = 8.9831528e-05  # Sen1Floods11 pixel size in degrees
    equator = row_pixel_areas_m2(from_origin(0, px, px, px), 1)[0]
    spain = row_pixel_areas_m2(from_origin(0, 38.0 + px, px, px), 1)[0]
    assert equator == pytest.approx(99.4, abs=0.5)  # about 9.94 m x 9.94 m
    assert spain / equator == pytest.approx(np.cos(np.radians(38.0)), rel=0.01)


def test_mask_area_geographic_and_projected():
    px = 8.9831528e-05
    mask = np.ones((10, 20), dtype=bool)
    geo = mask_area_km2(mask, from_origin(68.0, 27.0, px, px), "EPSG:4326")
    rows = row_pixel_areas_m2(from_origin(68.0, 27.0, px, px), 10)
    assert geo == pytest.approx(rows.sum() * 20 / 1e6)
    utm = mask_area_km2(mask, from_origin(500000, 3000000, 10, 10), "EPSG:32642")
    assert utm == pytest.approx(200 * 100 / 1e6)


def test_rotated_grid_is_rejected():
    with pytest.raises(ValueError):
        row_pixel_areas_m2(Affine(1e-4, 1e-6, 0, 0, -1e-4, 0), 5)

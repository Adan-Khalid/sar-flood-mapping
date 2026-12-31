"""Exact pixel areas on the WGS84 ellipsoid, for rasters on a latitude-longitude grid.

On a latitude-longitude grid a pixel is not a fixed size: it narrows towards the poles. The area
of the cell between latitudes phi1 and phi2 and a longitude step dlambda (radians) is

    A = (a^2 * dlambda / 2) * (q(phi2) - q(phi1))

with a the equatorial radius, e the eccentricity and

    q(phi) = (1 - e^2) * [ sin(phi) / (1 - e^2 sin^2(phi))
                           - 1/(2e) * ln((1 - e sin(phi)) / (1 + e sin(phi))) ]

(the authalic-latitude function, Snyder 1987, "Map Projections: A Working Manual", eq. 3-12).
"""

from __future__ import annotations

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_E = np.sqrt(WGS84_E2)


def q_function(lat_deg: np.ndarray | float) -> np.ndarray:
    s = np.sin(np.radians(lat_deg))
    e, e2 = WGS84_E, WGS84_E2
    return (1.0 - e2) * (
        s / (1.0 - e2 * s**2) - (1.0 / (2.0 * e)) * np.log((1.0 - e * s) / (1.0 + e * s))
    )


def cell_area_m2(lat1_deg, lat2_deg, dlon_deg) -> np.ndarray:
    """Area of latitude-longitude cells in m² (the order of the two latitudes does not matter)."""
    dq = q_function(lat2_deg) - q_function(lat1_deg)
    return np.abs(WGS84_A**2 * np.radians(dlon_deg) / 2.0 * dq)


def ellipsoid_area_m2() -> float:
    """Total surface of the WGS84 ellipsoid: 2 pi a^2 [1 + (1 - e^2)/(2e) ln((1 + e)/(1 - e))]."""
    e = WGS84_E
    return float(2 * np.pi * WGS84_A**2 * (1 + (1 - e**2) / (2 * e) * np.log((1 + e) / (1 - e))))


def row_pixel_areas_m2(transform: Affine, height: int) -> np.ndarray:
    """Pixel area for each row of a north-up raster on a latitude-longitude grid."""
    if transform.b != 0 or transform.d != 0:
        raise ValueError("rotated grids are not supported")
    top = transform.f + transform.e * np.arange(height)
    bottom = top + transform.e
    return cell_area_m2(top, bottom, abs(transform.a))


def mask_area_km2(mask: np.ndarray, transform: Affine, crs: CRS | str) -> float:
    """Area of the True pixels of a 2-D mask, in km².

    Geographic grid: exact ellipsoid area per row. Projected grid in metres: pixel count times
    pixel size, which is exact only for an equal-area projection (UTM is within about 0.1 %).
    """
    crs = CRS.from_user_input(crs)
    mask = np.asarray(mask, dtype=bool)
    if crs.is_geographic:
        per_row = mask.sum(axis=1)
        return float((per_row * row_pixel_areas_m2(transform, mask.shape[0])).sum() / 1e6)
    if crs.linear_units not in ("metre", "meter", "m"):
        raise ValueError(f"projected CRS must be in metres, got {crs.linear_units}")
    return float(mask.sum() * abs(transform.a * transform.e) / 1e6)

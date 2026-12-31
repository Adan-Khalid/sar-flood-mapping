"""Download the small vector layers used on the maps, from fixed versions, and record SHA-256.

  data/raw/basemap/geoBoundaries-PAK-ADM1.geojson   provinces, 2019 (public domain)
  data/raw/basemap/geoBoundaries-PAK-ADM2.geojson   districts, 2019 (public domain)
  data/raw/basemap/ne_10m_rivers_lake_centerlines.zip  rivers (Natural Earth, public domain)
  data/raw/kurosiwo/aoi/aoi.*   outline of the Kuro Siwo Pakistan 2022 labelled area (MIT)

Usage:
    uv run python -I scripts/download_basemap.py
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from pathlib import Path

GEOBOUNDARIES = "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/PAK"
KUROSIWO = (
    "https://raw.githubusercontent.com/Orion-AI-Lab/KuroSiwo-annotations/"
    "b930dd278dfec69986f4e33c742958c1199ec86c/polygons/EMSR1111009_Pakistan/aoi/01/r1_v1/aoi"
)
FILES = {
    **{
        f"basemap/geoBoundaries-PAK-{level}.geojson": (
            f"{GEOBOUNDARIES}/{level}/geoBoundaries-PAK-{level}.geojson"
        )
        for level in ("ADM1", "ADM2")
    },
    "basemap/ne_10m_rivers_lake_centerlines.zip": (
        "https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip"
    ),
    **{f"kurosiwo/aoi/aoi.{ext}": f"{KUROSIWO}/aoi.{ext}" for ext in ("shp", "shx", "dbf", "prj")},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path("data/raw")
    rows = []
    for rel, url in FILES.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file():
            with urllib.request.urlopen(url, timeout=120) as response:
                dest.write_bytes(response.read())
        rows.append({"file": rel, "bytes": dest.stat().st_size, "sha256": sha256(dest), "url": url})
        print(f"{rel}: {dest.stat().st_size / 1e6:.2f} MB")
    manifest = Path("reports/data/basemap_manifest.csv")
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "bytes", "sha256", "url"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()

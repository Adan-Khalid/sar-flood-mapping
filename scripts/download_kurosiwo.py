"""Download the Kuro Siwo expert outlines for Pakistan 2022 (about 81 MB) and record SHA-256.

From a fixed commit of https://github.com/Orion-AI-Lab/KuroSiwo-annotations (MIT licence):
  data/raw/kurosiwo/event/event.*   flood outlines drawn by experts (activation 1111009, Larkana)
  data/raw/kurosiwo/hydro/hydroA.*  permanent water (rivers, lakes, canals)
Used only to test the Sindh maps, never for training or tuning (docs/DATA_CARD.md, section 2).

Usage:
    uv run python -I scripts/download_kurosiwo.py
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "b930dd278dfec69986f4e33c742958c1199ec86c"
BASE = (
    f"https://raw.githubusercontent.com/Orion-AI-Lab/KuroSiwo-annotations/{COMMIT}/"
    "polygons/EMSR1111009_Pakistan/aoi/01/r1_v1"
)
EXTENSIONS = ("shp", "shx", "dbf", "prj", "cpg")
FILES = {
    **{f"event/event.{ext}": f"{BASE}/event/event.{ext}" for ext in EXTENSIONS},
    **{f"hydro/hydroA.{ext}": f"{BASE}/hydro/hydroA.{ext}" for ext in EXTENSIONS},
}
# Sizes listed for this commit by the GitHub API (git tree), checked after each download.
EXPECTED_BYTES = {
    "event/event.shp": 63_069_432,
    "event/event.dbf": 2_336_271,
    "event/event.shx": 381_516,
    "hydro/hydroA.shp": 14_295_432,
    "hydro/hydroA.dbf": 721_122,
    "hydro/hydroA.shx": 134_244,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    root = Path("data/raw/kurosiwo")
    rows = []
    for rel, url in FILES.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file():
            part = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=300) as response, open(part, "wb") as fh:
                for block in iter(lambda: response.read(1 << 20), b""):
                    fh.write(block)
            part.replace(dest)
        size = dest.stat().st_size
        if rel in EXPECTED_BYTES and size != EXPECTED_BYTES[rel]:
            raise SystemExit(f"{rel}: {size} bytes, expected {EXPECTED_BYTES[rel]}")
        rows.append({"file": rel, "bytes": size, "sha256": sha256(dest), "url": url})
        print(f"{rel}: {size / 1e6:.2f} MB")
    manifest = Path("reports/data/kurosiwo_manifest.csv")
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "bytes", "sha256", "url"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()

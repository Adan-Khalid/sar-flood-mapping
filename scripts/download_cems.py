"""Download the Copernicus EMS flood delineation for Larkana, 30 Aug 2022 (28.2 MiB), and check it.

Product: EMSR629, area of interest AOI01 Larkana, delineation r1 v2, drawn on SPOT optical
images of 30 Aug 2022 (docs/DATA_CARD.md, section 5). Copernicus Service Information is free,
full and open; credit "Copernicus Emergency Management Service (© 2022 European Union),
EMSR629". The server gives no checksum, so the file is checked against the size in its
headers and its SHA-256 goes into reports/data/cems_manifest.csv. The zip is unpacked into
data/raw/cems/EMSR629_AOI01_DEL/ (not in git).

Used only as a reference to score maps against, never for training or tuning.

Usage:
    uv run python -I scripts/download_cems.py
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR629/"
NAME = "EMSR629_AOI01_DEL_PRODUCT_r1_RTP01_v2_vector.zip"
HEADERS = {"User-Agent": "research-data-download"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def safe_extract(archive: Path, target: Path) -> list[zipfile.ZipInfo]:
    """Unpack the zip, refusing any member that would land outside the target folder."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        for info in members:
            dest = (target / info.filename).resolve()
            if root not in dest.parents and dest != root:
                raise SystemExit(f"unsafe path in zip: {info.filename}")
        zf.extractall(target)
    return members


def main() -> None:
    root = Path("data/raw/cems")
    root.mkdir(parents=True, exist_ok=True)
    url = BASE + NAME
    expected = remote_size(url)
    dest = root / NAME
    if not (dest.is_file() and dest.stat().st_size == expected):
        part = dest.with_suffix(".zip.part")
        request = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=600) as response, open(part, "wb") as fh:
            for block in iter(lambda: response.read(1 << 20), b""):
                fh.write(block)
        part.replace(dest)
    size = dest.stat().st_size
    if size != expected:
        raise SystemExit(f"{NAME}: {size} bytes, expected {expected}")
    digest = sha256(dest)
    print(f"{NAME}: {size / 2**20:.1f} MiB, size matches the server, SHA-256 {digest}")

    members = safe_extract(dest, root / "EMSR629_AOI01_DEL")
    out = Path("reports/data/cems_manifest.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "bytes", "sha256_of_zip"])
        writer.writerow([NAME, size, digest])
        for info in members:
            if not info.is_dir():
                writer.writerow([info.filename, info.file_size, ""])
    print(f"{sum(not m.is_dir() for m in members)} files unpacked; list in {out}")


if __name__ == "__main__":
    main()

"""Download TU Wien's Sentinel-1 flood maps for Pakistan 2022 (347.5 MiB) and check them.

Dataset: Roth F, et al., "Sentinel-1 based analysis of the Pakistan Flood in 2022", TU Wien
research data, version 1.0.0, DOI 10.48436/zvvmh-nan78, CC BY 4.0 (docs/DATA_CARD.md,
section 4). Only FLOOD-HM-MASKED.zip, the flood map of every Sentinel-1 pass, is needed. The
file's size and MD5 are taken from the repository's API at run time and checked after the
download; the zip is unpacked into data/raw/tuwien/FLOOD-HM-MASKED/.

Used only as another algorithm's map to compare with, never for training or tuning.

Usage:
    uv run python -I scripts/download_tuwien.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://researchdata.tuwien.at/api/records/zvvmh-nan78"
NAME = "FLOOD-HM-MASKED.zip"
HEADERS = {"User-Agent": "research-data-download"}


def get_json(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return json.load(r)


def md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324  (the repository publishes MD5, used only as a checksum)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    root = Path("data/raw/tuwien")
    root.mkdir(parents=True, exist_ok=True)
    entry = next(e for e in get_json(f"{RECORD}/files")["entries"] if e["key"] == NAME)
    expected_md5 = entry["checksum"].removeprefix("md5:")
    dest = root / NAME
    if not (dest.is_file() and dest.stat().st_size == entry["size"]):
        part = dest.with_suffix(".zip.part")
        url = entry["links"]["content"]
        request = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=600) as response, open(part, "wb") as fh:
            for block in iter(lambda: response.read(1 << 20), b""):
                fh.write(block)
        part.replace(dest)
    size, got = dest.stat().st_size, md5(dest)
    if size != entry["size"] or got != expected_md5:
        raise SystemExit(f"{NAME}: {size} bytes, MD5 {got}; expected {entry['size']}, "
                         f"{expected_md5}")  # fmt: skip
    print(f"{NAME}: {size / 2**20:.1f} MiB, MD5 matches the repository")
    out = root / "FLOOD-HM-MASKED"
    with zipfile.ZipFile(dest) as zf:
        for info in zf.infolist():  # keep every member inside the target folder
            target = (out / info.filename).resolve()
            if not target.is_relative_to(out.resolve()):
                raise SystemExit(f"unsafe path in zip: {info.filename}")
        zf.extractall(out)
        members = [i for i in zf.infolist() if not i.is_dir()]
    print(f"unpacked {len(members)} files into {out}")
    manifest = Path("reports/data/tuwien_manifest.csv")
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "bytes", "md5", "source"])
        writer.writeheader()
        writer.writerow({"file": NAME, "bytes": size, "md5": got, "source": RECORD})
        for i in members:
            writer.writerow({"file": f"FLOOD-HM-MASKED/{i.filename}", "bytes": i.file_size,
                             "md5": "", "source": NAME})  # fmt: skip
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()

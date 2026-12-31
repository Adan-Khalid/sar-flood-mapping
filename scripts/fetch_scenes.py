"""Download Sentinel-1 scenes from the Copernicus Data Space by catalogue ID, and check them.

Credentials come from environment variables (or a local .env file, never committed):
CDSE_USERNAME and CDSE_PASSWORD. The catalogue search itself needs no account
(scripts/search_scenes.py); only downloads do.

Each scene is about 1.7 GB. It is written to <out>/<name>.zip.part, then checked against the
size and MD5 hash the catalogue lists, and only then renamed to .zip. A complete file is
skipped on the next run.

Usage:
    # log in and list the chosen scenes with size and MD5, without downloading
    uv run python -I scripts/fetch_scenes.py --dates 2022-05-26 2022-08-30 2022-09-11 --check
    uv run python -I scripts/fetch_scenes.py --dates 2022-05-26 2022-08-30 2022-09-11
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from shapely.geometry import Point, shape

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products({id})"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
CHUNK = 8 << 20
# The study-area scene must contain both towns (lon, lat from configs/places_sindh.csv).
ANCHORS = {"Larkana": (68.21015, 27.55648), "Dadu": (67.7805, 26.72748)}


def read_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE lines from .env into the environment (existing variables win)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def access_token() -> str:
    user, password = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
    if not user or not password:
        raise SystemExit("Set CDSE_USERNAME and CDSE_PASSWORD (see .env.example)")
    body = urllib.parse.urlencode(
        {
            "grant_type": "password",
            "username": user,
            "password": password,
            "client_id": "cdse-public",
        }
    ).encode()
    with urllib.request.urlopen(urllib.request.Request(TOKEN_URL, data=body), timeout=60) as r:
        return json.load(r)["access_token"]


def catalogue_entry(product_id: str) -> dict:
    with urllib.request.urlopen(CATALOGUE.format(id=product_id), timeout=60) as r:
        return json.load(r)


def md5_of(path: Path) -> str:
    digest = hashlib.md5()  # integrity check only
    with open(path, "rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def fetch(product_id: str, out: Path, token: str) -> Path:
    entry = catalogue_entry(product_id)
    name = entry["Name"].removesuffix(".SAFE")
    size = int(entry["ContentLength"])
    md5 = next(c["Value"] for c in entry["Checksum"] if c["Algorithm"] == "MD5")
    dest = out / f"{name}.zip"
    if dest.is_file() and dest.stat().st_size == size and md5_of(dest) == md5:
        print(f"{name}: already complete")
        return dest
    part = dest.with_suffix(".zip.part")
    request = urllib.request.Request(
        DOWNLOAD.format(id=product_id), headers={"Authorization": f"Bearer {token}"}
    )
    with urllib.request.urlopen(request, timeout=120) as r, open(part, "wb") as fh:
        done = 0
        while block := r.read(CHUNK):
            fh.write(block)
            done += len(block)
            print(f"\r{name}: {done / 1e9:.2f} / {size / 1e9:.2f} GB", end="", flush=True)
    print()
    if part.stat().st_size != size or md5_of(part) != md5:
        raise SystemExit(f"{name}: size or MD5 does not match the catalogue; file kept as .part")
    part.replace(dest)
    print(f"{name}: verified (size and MD5)")
    return dest


def select_scenes(footprints: Path, dates: list[str], orbit: int) -> pd.DataFrame:
    """Scenes of one orbit track whose outline contains every anchor town (one per date)."""
    rows = []
    for feature in json.loads(footprints.read_text(encoding="utf-8"))["features"]:
        props = feature["properties"]
        if props["relative_orbit"] != orbit or props["date"] not in dates:
            continue
        outline = shape(feature["geometry"])
        if all(outline.contains(Point(lon, lat)) for lon, lat in ANCHORS.values()):
            rows.append(props)
    chosen = pd.DataFrame(rows)
    found = set(chosen.date) if len(chosen) else set()
    if sorted(found) != sorted(set(dates)) or len(chosen) != len(set(dates)):
        raise SystemExit(f"expected one orbit-{orbit} scene per date over {list(ANCHORS)}")
    return chosen.sort_values("date")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", required=True, help="scene dates, YYYY-MM-DD")
    parser.add_argument("--orbit", type=int, default=78)
    parser.add_argument(
        "--footprints", type=Path, default=Path("reports/scenes/sindh_2022_footprints.geojson")
    )
    parser.add_argument("--out", type=Path, default=Path("data/raw/sentinel1"))
    parser.add_argument(
        "--check", action="store_true", help="log in and list the scenes, download nothing"
    )
    args = parser.parse_args()
    read_dotenv()

    chosen = select_scenes(args.footprints, args.dates, args.orbit)
    print(f"{len(chosen)} scene(s), {chosen.size_gb.sum():.1f} GB")
    token = access_token()
    print("Login works (access token received)")
    if args.check:
        for _, row in chosen.iterrows():
            entry = catalogue_entry(row["id"])
            md5 = next(c["Value"] for c in entry["Checksum"] if c["Algorithm"] == "MD5")
            size = int(entry["ContentLength"]) / 1e9
            print(f"{row['date']}  {entry['Name']}  {size:.2f} GB  MD5 {md5}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for i, (_, row) in enumerate(chosen.iterrows()):
        if i:  # access tokens expire after a few minutes, so take a fresh one per scene
            token = access_token()
        fetch(row["id"], args.out, token)


if __name__ == "__main__":
    main()

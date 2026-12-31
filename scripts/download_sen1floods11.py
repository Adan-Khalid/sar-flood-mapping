"""Download the hand-labelled part of Sen1Floods11 (about 0.74 GB) and check every file.

What it fetches from the public bucket gs://sen1floods11 (v1.1):
  - HandLabeled/S1Hand           Sentinel-1 VV and VH chips (dB)
  - HandLabeled/LabelHand        hand labels (-1 no data, 0 dry, 1 water)
  - HandLabeled/JRCWaterHand     JRC permanent-water layer cut to each chip
  - HandLabeled/S1OtsuLabelHand  the dataset authors' own Otsu labels
  - splits/flood_handlabeled/*   the official split files
  - Sen1Floods11_Metadata.geojson  event names, dates and orbits

Files keep the bucket's folder layout under --out. Running it again skips files that are
already complete. A manifest (file, bytes, MD5) is written to reports/data/.

Usage:
    uv run python -I scripts/download_sen1floods11.py --out data/raw/sen1floods11
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from sarflood.download import fetch, list_objects
from sarflood.sen1floods11 import BUCKET, HAND_PREFIX, LAYERS, METADATA_OBJECT, SPLIT_PREFIX


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("reports/data/sen1floods11_manifest.csv")
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    remote = []
    for layer in LAYERS:
        remote += list_objects(BUCKET, f"{HAND_PREFIX}{layer}/")
    remote += list_objects(BUCKET, SPLIT_PREFIX)
    remote += [f for f in list_objects(BUCKET, METADATA_OBJECT) if f.name == METADATA_OBJECT]

    total_gb = sum(f.size for f in remote) / 1e9
    print(f"{len(remote)} files, {total_gb:.3f} GB to check or download into {args.out}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch, BUCKET, f, args.out): f for f in remote}
        for job in tqdm(as_completed(jobs), total=len(jobs), unit="file"):
            job.result()  # raises if any file failed its size or MD5 check

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["object", "bytes", "md5_base64"])
        for f in sorted(remote, key=lambda r: r.name):
            writer.writerow([f.name, f.size, f.md5_b64])
    print(f"All {len(remote)} files verified (size and MD5). Manifest: {args.manifest}")


if __name__ == "__main__":
    main()

"""Check the downloaded Sen1Floods11 hand-labelled chips and summarise them per flood event.

Checks (each one recorded as pass or fail in reports/data/data_checks.json):
  - 446 chips, 11 events, every chip has all four layers
  - radar chips have 2 bands, 512 x 512 pixels, EPSG:4326, and line up with their labels
  - label values are only -1, 0 and 1
  - the official split files cover every chip exactly once
Outputs:
  reports/data/chip_stats.csv            one row per chip
  reports/data/chip_counts.csv           one row per event, plus a total row
  reports/data/official_split_by_event.csv  how many chips of each event are in each split file
  reports/data/data_checks.json          the checks above

Usage:
    uv run python -I scripts/check_sen1floods11.py --root data/raw/sen1floods11
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod
from tqdm import tqdm

from sarflood.sen1floods11 import (
    EVENTS,
    HAND_PREFIX,
    LAYERS,
    METADATA_LOCATION_TO_EVENT,
    METADATA_OBJECT,
    SPLIT_FILES,
    chip_id_from_filename,
    event_of,
    layer_path,
    load_chip,
    read_split_ids,
    water_fraction,
)

GEOD = Geod(ellps="WGS84")


def pixel_size_m(transform, rows: int) -> tuple[float, float]:
    """Pixel width and height in metres at the chip centre (geodesic distance)."""
    lon0, lat0 = transform * (0, rows / 2)
    lon1, _ = transform * (1, rows / 2)
    _, lat1 = transform * (0, rows / 2 + 1)
    _, _, width = GEOD.inv(lon0, lat0, lon1, lat0)
    _, _, height = GEOD.inv(lon0, lat0, lon0, lat1)
    return width, height


def event_dates(root: Path) -> pd.DataFrame:
    meta = json.loads((root / METADATA_OBJECT).read_text(encoding="utf-8"))
    rows = []
    for feature in meta["features"]:
        props = feature["properties"]
        event = METADATA_LOCATION_TO_EVENT.get(props["location"], props["location"])
        if event in EVENTS:
            rows.append(
                {
                    "event": event,
                    "s1_date": props["s1_date"].replace("/", "-"),
                    "orbit": props.get("orbit"),
                    "relative_orbit": props.get("rel_orbit_num"),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--out", type=Path, default=Path("reports/data"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    s1_dir = args.root / HAND_PREFIX / "S1Hand"
    chip_ids = sorted(chip_id_from_filename(p.name) for p in s1_dir.glob("*_S1Hand.tif"))
    checks: dict[str, dict] = {}

    missing = [
        (c, layer)
        for c in chip_ids
        for layer in LAYERS
        if not layer_path(args.root, layer, c).is_file()
    ]
    checks["all_four_layers_present"] = {"pass": not missing, "missing": missing[:20]}

    rows = []
    bad_shape, bad_crs, bad_labels = [], [], []
    for cid in tqdm(chip_ids, unit="chip"):
        chip = load_chip(args.root, cid)  # raises if radar and label grids differ
        if chip.vv.shape != (512, 512):
            bad_shape.append(cid)
        if chip.crs != "EPSG:4326":
            bad_crs.append(cid)
        values = set(np.unique(chip.label).tolist())
        if not values <= {-1, 0, 1}:
            bad_labels.append((cid, sorted(values)))
        valid = chip.valid
        width_m, height_m = pixel_size_m(chip.transform, chip.vv.shape[0])
        row = {
            "chip_id": cid,
            "event": event_of(cid),
            "rows": chip.vv.shape[0],
            "cols": chip.vv.shape[1],
            "pixel_width_m": round(width_m, 2),
            "pixel_height_m": round(height_m, 2),
            "labelled_fraction": float((chip.label != -1).mean()),
            "radar_nan_fraction": float((~np.isfinite(chip.vv) | ~np.isfinite(chip.vh)).mean()),
            "valid_fraction": float(valid.mean()),
            "water_fraction": water_fraction(chip.label),
            "water_pixels": int((chip.label == 1).sum()),
            "dry_pixels": int((chip.label == 0).sum()),
        }
        for band in ("vv", "vh"):
            data = getattr(chip, band)[valid]
            water = getattr(chip, band)[valid & (chip.label == 1)]
            dry = getattr(chip, band)[valid & (chip.label == 0)]
            row[f"{band}_p02_db"] = float(np.percentile(data, 2)) if data.size else np.nan
            row[f"{band}_median_db"] = float(np.median(data)) if data.size else np.nan
            row[f"{band}_p98_db"] = float(np.percentile(data, 98)) if data.size else np.nan
            row[f"{band}_water_median_db"] = float(np.median(water)) if water.size else np.nan
            row[f"{band}_dry_median_db"] = float(np.median(dry)) if dry.size else np.nan
        rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_csv(args.out / "chip_stats.csv", index=False, float_format="%.4f")

    checks["chip_count_is_446"] = {"pass": len(chip_ids) == 446, "found": len(chip_ids)}
    checks["eleven_events"] = {
        "pass": sorted(stats["event"].unique()) == sorted(EVENTS),
        "found": sorted(stats["event"].unique()),
    }
    checks["shape_512x512"] = {"pass": not bad_shape, "failing": bad_shape[:20]}
    checks["crs_epsg4326"] = {"pass": not bad_crs, "failing": bad_crs[:20]}
    checks["label_values_in_-1_0_1"] = {"pass": not bad_labels, "failing": bad_labels[:20]}

    # Per-event summary.
    dates = event_dates(args.root)
    per_event = (
        stats.groupby("event")
        .agg(
            chips=("chip_id", "count"),
            water_pixels=("water_pixels", "sum"),
            dry_pixels=("dry_pixels", "sum"),
            chips_without_water=("water_pixels", lambda s: int((s == 0).sum())),
            median_chip_water_fraction=("water_fraction", "median"),
            vh_water_median_db=("vh_water_median_db", "median"),
            vh_dry_median_db=("vh_dry_median_db", "median"),
        )
        .reset_index()
    )
    per_event["water_share_of_labelled"] = per_event["water_pixels"] / (
        per_event["water_pixels"] + per_event["dry_pixels"]
    )
    # Approximate area of the water labels, from each chip's pixel size at its centre.
    # The exact ellipsoid area function comes later (src/sarflood/area.py).
    stats["water_km2_approx"] = (
        stats["water_pixels"] * stats["pixel_width_m"] * stats["pixel_height_m"] / 1e6
    )
    per_event = per_event.merge(
        stats.groupby("event")["water_km2_approx"].sum().reset_index(), on="event", how="left"
    )
    per_event["country"] = per_event["event"].map(EVENTS)
    per_event = per_event.merge(dates, on="event", how="left")
    order = [
        "event", "country", "s1_date", "orbit", "relative_orbit", "chips", "chips_without_water",
        "water_pixels", "dry_pixels", "water_share_of_labelled", "median_chip_water_fraction",
        "water_km2_approx", "vh_water_median_db", "vh_dry_median_db",
    ]  # fmt: skip
    per_event = per_event[order].sort_values("event")
    total = {
        "event": "TOTAL",
        "chips": per_event["chips"].sum(),
        "chips_without_water": per_event["chips_without_water"].sum(),
        "water_pixels": per_event["water_pixels"].sum(),
        "dry_pixels": per_event["dry_pixels"].sum(),
        "water_km2_approx": per_event["water_km2_approx"].sum(),
    }
    total["water_share_of_labelled"] = total["water_pixels"] / (
        total["water_pixels"] + total["dry_pixels"]
    )
    per_event = pd.concat([per_event, pd.DataFrame([total])], ignore_index=True)
    per_event.to_csv(args.out / "chip_counts.csv", index=False, float_format="%.4f")

    # Official split files, per event.
    split_ids = read_split_ids(args.root)
    listed = [c for ids in split_ids.values() for c in ids]
    checks["official_splits_cover_each_chip_once"] = {
        "pass": sorted(listed) == chip_ids,
        "listed": len(listed),
        "unique": len(set(listed)),
    }
    split_rows = []
    for split, ids in split_ids.items():
        for cid in ids:
            split_rows.append({"event": event_of(cid), "split": split})
    by_event = pd.crosstab(pd.DataFrame(split_rows)["event"], pd.DataFrame(split_rows)["split"])
    by_event = by_event.reindex(columns=list(SPLIT_FILES), fill_value=0)
    by_event["events_shared_with_train"] = (by_event["train"] > 0) & (
        (by_event["valid"] > 0) | (by_event["test"] > 0)
    )
    by_event.reset_index().to_csv(args.out / "official_split_by_event.csv", index=False)
    checks["note_official_test_events_also_in_train"] = {
        "events_in_both_train_and_test": sorted(
            by_event.index[(by_event["train"] > 0) & (by_event["test"] > 0)].tolist()
        )
    }

    (args.out / "data_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    failed = [name for name, c in checks.items() if c.get("pass") is False]
    print(per_event.to_string(index=False))
    print()
    print(by_event.to_string())
    print()
    print("All checks passed." if not failed else f"FAILED checks: {failed}")


if __name__ == "__main__":
    main()

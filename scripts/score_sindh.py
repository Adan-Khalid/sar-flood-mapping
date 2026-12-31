"""Score the Sindh water maps against the Kuro Siwo expert outlines (test only, nothing tuned).

1. Label raster on the 10 m grid of the SNAP images (data/processed/sindh/kurosiwo_labels.tif):
   0 dry, 1 permanent water (`hydro` layer), 2 flood (`event` layer), 255 outside the study
   area or the outlines' area. Where the two layers overlap, permanent water wins.
2. For every date and method of every map set that covers all dates (sarflood.sindh.MAP_SETS:
   the thresholds and U-Nets, and TerraMind once mapped), three ways of scoring (areas in km²
   on the WGS84 ellipsoid):
     all_water   truth: permanent water or flood; prediction: water (the training target)
     flood_only  truth: flood; prediction: water; permanent-water pixels left out
     new_water   truth: flood; prediction: water on the date but dry on 26 May (same method);
                 permanent-water pixels left out
   The outlines were drawn on one image only (most likely 11 Sep); scores on the other dates
   show which image they match best, they are not accuracy on those dates.
3. Pooled scores for the study area and each district. Bootstrap 95 % intervals resample the
   1,024 x 1,024 pixel blocks (about 10 km) of the study area, 10,000 draws, seed 0; the same
   draws are used for every method, so differences are paired: every method against the Lee
   threshold, and each TerraMind model against the U-Net trained on the same chips.

Outputs in reports/sindh/: labels_summary.json, scores.csv, score_differences.csv and
label_crosstab.csv (how much of each method's water falls on dry, permanent-water and flood
pixels).

Usage:
    uv run python -I scripts/score_sindh.py --dates 2022-05-26 2022-08-30 2022-09-11
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

from sarflood.area import row_pixel_areas_m2
from sarflood.evaluation import bootstrap_pooled_iou
from sarflood.metrics import scores
from sarflood.scene import tiles
from sarflood.sindh import DISTRICTS, MAP_SETS, available_sets, district_raster

REFERENCE = "vh_tuned_lee"  # strongest threshold, the baseline every method is compared with
# The main question (TerraMind against the U-Net), each pair trained on the same chips
NETWORK_PAIRS = (("terramind_final", "unet_final"),
                 ("terramind_final_no_pakistan", "unet_final_no_pakistan"))  # fmt: skip
SCHEMES = ("all_water", "flood_only", "new_water")
BEFORE = "2022-05-26"
NODATA = 255
BLOCK = 1024
DRY, PERMANENT, FLOOD = 0, 1, 2
ADM2 = Path("data/raw/basemap/geoBoundaries-PAK-ADM2.geojson")


def build_labels(args, ref) -> dict:
    """Write the label raster on the grid of `ref` and return a summary of the outlines."""
    shapes = {}
    for name, path in (("event", args.event), ("hydro", args.hydro), ("aoi", args.aoi)):
        frame = gpd.read_file(path)
        shapes[name] = (frame.crs.to_string(), len(frame), frame.to_crs(4326).geometry)
    grid = {"out_shape": (ref.height, ref.width), "transform": ref.transform, "dtype": "uint8"}
    flood = rasterize(((g, 1) for g in shapes["event"][2]), **grid).astype(bool)
    hydro = rasterize(((g, 1) for g in shapes["hydro"][2]), **grid).astype(bool)
    aoi = rasterize(((g, 1) for g in shapes["aoi"][2]), **grid).astype(bool)
    districts = district_raster(args.study_area, args.adm2, ref.height, ref.width, ref.transform)
    labels = np.full((ref.height, ref.width), DRY, dtype="uint8")
    labels[flood] = FLOOD
    labels[hydro] = PERMANENT
    labels[~aoi | (districts == 0)] = NODATA
    profile = {
        "driver": "GTiff",
        "height": ref.height,
        "width": ref.width,
        "count": 1,
        "dtype": "uint8",
        "crs": ref.crs,
        "transform": ref.transform,
        "nodata": NODATA,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
    }
    args.labels.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.labels, "w", **profile) as dst:
        dst.write(labels, 1)
        dst.set_band_description(1, "kurosiwo: 0 dry, 1 permanent water, 2 flood")
    row_km2 = row_pixel_areas_m2(ref.transform, ref.height) / 1e6
    inside = districts > 0
    km2 = {k: float(((inside & m).sum(axis=1) * row_km2).sum()) for k, m in
           {"flood": flood & ~hydro, "permanent": hydro, "overlap": flood & hydro,
            "outside_outline_area": ~aoi}.items()}  # fmt: skip
    return {
        "made_by": "scripts/score_sindh.py",
        "label_raster": args.labels.as_posix(),
        "rule": "pixel centre inside a polygon; permanent water wins where both layers overlap",
        "polygons": {k: {"source_crs": v[0], "count": v[1]} for k, v in shapes.items()},
        "study_area_km2": {k: round(v, 1) for k, v in km2.items()},
    }


def block_tables(args, dates: list[str], files: list[tuple[str, str]]) -> tuple[np.ndarray, list]:
    """Area tables per block: [block, date, method, kind, zone, label, prediction] in km².

    `files` lists (map set, method) in the order of the method axis; each method's new water
    is taken against the 26 May map of the same set.

    kind 0 is the map itself, kind 1 the new-water map (water on the date, dry on 26 May).
    zone 0 is outside the study area, 1 and 2 the districts. label 0, 1, 2 or 3 (no label);
    prediction 0 dry, 1 water, 2 no data.
    """
    with rasterio.open(args.labels) as lab:
        labels_src, transform, height, width = lab, lab.transform, lab.height, lab.width
        districts = district_raster(args.study_area, args.adm2, height, width, transform)
        row_km2 = row_pixel_areas_m2(transform, height) / 1e6
        sets = sorted({s for s, _ in files})
        sources = {
            (s, d): rasterio.open(args.maps / MAP_SETS[s]["water"].format(date=d))
            for s in sets
            for d in dates
        }
        for (s, _), src in sources.items():
            if tuple(src.descriptions) != MAP_SETS[s]["methods"]:
                raise SystemExit(f"{src.name}: bands {src.descriptions}, expected {s} methods")
        blocks, kept = [], []
        try:
            for t in tiles(height, width, BLOCK, 0):
                rows, cols = t.core.toslices()
                zone = districts[rows, cols].astype(np.int64)
                if not (zone > 0).any():
                    continue
                label = labels_src.read(1, window=t.core).astype(np.int64)
                label[label == NODATA] = 3
                if not (label[zone > 0] < 3).any():
                    continue
                area = np.broadcast_to(row_km2[rows][:, None], zone.shape).ravel()
                maps = {key: src.read(window=t.core) for key, src in sources.items()}
                table = np.zeros((len(dates), len(files), 2, 3, 4, 3))
                for d, date in enumerate(dates):
                    for m, (s, method) in enumerate(files):
                        band = MAP_SETS[s]["methods"].index(method)
                        pred = maps[(s, date)][band].astype(np.int64)
                        prior = maps[(s, BEFORE)][band]
                        new = np.where((pred == 1) & (prior == 1), 0, pred)
                        for kind, p in enumerate((pred, new)):
                            p = np.where(p == NODATA, 2, p)
                            if kind == 1:
                                p = np.where(prior == NODATA, 2, p)
                            code = (zone * 4 + label) * 3 + p
                            hist = np.bincount(code.ravel(), weights=area, minlength=36)
                            table[d, m, kind] = hist.reshape(3, 4, 3)
                blocks.append(table)
                kept.append(t)
        finally:
            for src in sources.values():
                src.close()
    return np.stack(blocks), kept


def confusion(table: np.ndarray, scheme: str) -> np.ndarray:
    """TP, FP, FN, TN (last axis) from tables with trailing axes [kind, label, prediction]."""
    kind = 1 if scheme == "new_water" else 0
    t = table[..., kind, :, :]
    if scheme == "all_water":
        wet, dry = t[..., [PERMANENT, FLOOD], :].sum(axis=-2), t[..., DRY, :]
    else:  # permanent-water pixels left out
        wet, dry = t[..., FLOOD, :], t[..., DRY, :]
    return np.stack([wet[..., 1], dry[..., 1], wet[..., 0], dry[..., 0]], axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/sindh/kurosiwo_labels.tif"))  # fmt: skip
    parser.add_argument("--event", type=Path, default=Path("data/raw/kurosiwo/event/event.shp"))
    parser.add_argument("--hydro", type=Path, default=Path("data/raw/kurosiwo/hydro/hydroA.shp"))
    parser.add_argument("--aoi", type=Path, default=Path("data/raw/kurosiwo/aoi/aoi.shp"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    parser.add_argument("--adm2", type=Path, default=ADM2)
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    if BEFORE not in args.dates:
        raise SystemExit(f"{BEFORE} is needed for the new-water scores")
    args.reports.mkdir(parents=True, exist_ok=True)

    sets = available_sets(args.maps, args.dates, args.reports)
    if "main" not in sets:
        raise SystemExit("the main maps (thresholds and U-Net) must exist for every date")
    files = [(s, m) for s in sets for m in MAP_SETS[s]["methods"]]
    methods = [m for _, m in files]
    print(f"map sets: {', '.join(sets)}", flush=True)
    if not args.labels.is_file():
        with rasterio.open(args.maps / MAP_SETS["main"]["water"].format(date=args.dates[0])) as ref:
            summary = build_labels(args, ref)
        (args.reports / "labels_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary["study_area_km2"]), flush=True)

    tables, kept = block_tables(args, args.dates, files)  # [block, date, method, kind, ...]
    print(f"{len(kept)} blocks with labelled pixels in the study area", flush=True)
    zones = {"Study area": [1, 2], **{n: [i + 1] for i, n in enumerate(DISTRICTS)}}
    score_rows, diff_rows, cross_rows = [], [], []
    pairs = [(m, REFERENCE) for m in methods if m != REFERENCE]
    pairs += [(a, b) for a, b in NETWORK_PAIRS if a in methods and b in methods]
    pairs = [(methods.index(a), methods.index(b)) for a, b in pairs]
    for d, date in enumerate(args.dates):
        for scheme in SCHEMES:
            if scheme == "new_water" and date == BEFORE:
                continue
            for zone, ids in zones.items():
                per_block = confusion(tables[:, d][:, :, :, ids].sum(axis=3), scheme)  # [b, m, 4]
                ious = None
                if zone == "Study area":
                    ious = bootstrap_pooled_iou(per_block[..., :3], args.draws, seed=0)
                for m, method in enumerate(methods):
                    tp, fp, fn, tn = per_block[:, m].sum(axis=0)
                    s = scores(tp, fp, fn, tn)
                    truth, pred = tp + fn, tp + fp
                    row = {"date": date, "scheme": scheme, "method": method, "zone": zone,
                           "tp_km2": tp, "fp_km2": fp, "fn_km2": fn, "tn_km2": tn,
                           "truth_km2": truth, "pred_km2": pred,
                           "area_error_pct": 100 * (pred - truth) / truth if truth else np.nan,
                           **s}  # fmt: skip
                    if ious is not None:
                        row["iou_lo"], row["iou_hi"] = np.nanpercentile(ious[:, m], [2.5, 97.5])
                    score_rows.append(row)
                if ious is None:
                    continue
                totals = per_block.sum(axis=0)  # [method, 4]
                for a, b in pairs:  # same bootstrap draws for both, so the difference is paired
                    diff = ious[:, a] - ious[:, b]
                    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                    point = scores(*totals[a][:3])["iou"] - scores(*totals[b][:3])["iou"]
                    better = float((diff > 0).mean())
                    diff_rows.append({"date": date, "scheme": scheme, "method": methods[a],
                                      "reference": methods[b], "iou_difference": point,
                                      "lo": lo, "hi": hi,
                                      "share_of_draws_better": better})  # fmt: skip
        for zone, ids in zones.items():
            t = tables[:, d, :, 0][:, :, ids].sum(axis=(0, 2))  # [method, label, prediction]
            for m, method in enumerate(methods):
                cross_rows.append({"date": date, "method": method, "zone": zone,
                                   "water_on_dry_km2": t[m, DRY, 1],
                                   "water_on_permanent_km2": t[m, PERMANENT, 1],
                                   "water_on_flood_km2": t[m, FLOOD, 1],
                                   "dry_km2": t[m, DRY, :2].sum(),
                                   "permanent_km2": t[m, PERMANENT, :2].sum(),
                                   "flood_km2": t[m, FLOOD, :2].sum()})  # fmt: skip
    for name, rows in (("scores", score_rows), ("score_differences", diff_rows),
                       ("label_crosstab", cross_rows)):  # fmt: skip
        frame = pd.DataFrame(rows).round(4)
        frame.to_csv(args.reports / f"{name}.csv", index=False)
    view = pd.DataFrame(score_rows).query("zone == 'Study area'")
    cols = ["date", "scheme", "method", "iou", "iou_lo", "iou_hi", "precision", "recall",
            "area_error_pct"]  # fmt: skip
    print(view[cols].round(3).to_string(index=False))
    print(pd.DataFrame(diff_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

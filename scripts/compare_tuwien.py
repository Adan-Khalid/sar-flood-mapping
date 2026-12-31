"""Compare the Sindh maps with TU Wien's flood maps made from the same Sentinel-1 passes.

TU Wien's maps (Roth et al. 2023, DOI 10.48436/zvvmh-nan78, CC BY 4.0; the algorithm behind
part of Copernicus Global Flood Monitoring) come from the same orbit-78 images of 30 Aug and
11 Sep 2022 that this project maps (VV only, 20 m, Equi7Grid), so differences come from the
methods, not from the data. Their maps show flood only: water that is not normally there.

1. The TU Wien tiles of the same acquisition (start time 01:25:51) are reprojected onto the
   10 m grid of the SNAP images with nearest neighbour:
   data/processed/sindh/<date>_tuwien_flood.tif (0 no flood, 1 flood, 255 no data, meaning
   outside the pass or masked by TU Wien where its method cannot see floods).
2. 11 Sep against the Kuro Siwo outlines, flood only (permanent water left out, as in E7), for
   TU Wien, the Lee threshold, the U-Net and TerraMind, with the blocks and bootstrap of
   scripts/score_sindh.py:
     tuwien_area  only pixels TU Wien maps (its mask applied to every method), paired
                  differences against TU Wien
     full         every mapped pixel; TU Wien's masked pixels count as "no flood", as a user
                  of its map would read them (the other methods then match E7)
3. Both dates: flooded km² in the study area, for TU Wien and for each method (water outside
   the experts' permanent water, and new water against its own 26 May map), and agreement
   (IoU) between TU Wien and each method on pixels both map.

Outputs in reports/sindh/: tuwien_scores.csv, tuwien_differences.csv, tuwien_areas.csv

Usage:
    uv run python -I scripts/compare_tuwien.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

from sarflood.area import row_pixel_areas_m2
from sarflood.evaluation import bootstrap_pooled_iou
from sarflood.metrics import scores
from sarflood.scene import tiles
from sarflood.sindh import district_raster, water_band

DATES = ("2022-08-30", "2022-09-11")
BEFORE, TEST = "2022-05-26", "2022-09-11"
START = "012551"  # start time of the orbit-78 slice this project uses, same on both dates
METHODS = ("vh_tuned_lee", "unet_final", "terramind_final")
NODATA, BLOCK = 255, 1024
DRY, PERMANENT, FLOOD = 0, 1, 2


def tuwien_on_grid(args, date: str, profile: dict) -> Path:
    """Mosaic the TU Wien tiles of one acquisition onto the SNAP grid; returns the file."""
    out_path = args.maps / f"{date}_tuwien_flood.tif"
    if out_path.is_file():
        return out_path
    stamp = date.replace("-", "") + "T" + START
    files = sorted(args.tuwien.rglob(f"FLOOD-HM-MASKED_{stamp}__VV_D078_*.tif"))
    if not files:
        raise SystemExit(f"no TU Wien tiles for {stamp}")
    h, w, dst_transform, dst_crs = (profile["height"], profile["width"], profile["transform"],
                                    profile["crs"])  # fmt: skip
    mosaic = np.full((h, w), NODATA, dtype="uint8")
    left, top = dst_transform * (0, 0)
    right, bottom = dst_transform * (w, h)
    for f in files:
        with rasterio.open(f) as src:
            bounds = transform_bounds(dst_crs, src.crs, left, bottom, right, top, densify_pts=51)
            window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
            window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            data = src.read(1, window=window)
            part = np.full((h, w), NODATA, dtype="uint8")
            reproject(data, part, src_transform=src.window_transform(window), src_crs=src.crs,
                      src_nodata=NODATA, dst_transform=dst_transform, dst_crs=dst_crs,
                      dst_nodata=NODATA, resampling=Resampling.nearest)  # fmt: skip
        mosaic = np.where(part != NODATA, part, mosaic)
        print(f"{date}: {f.name}", flush=True)
    out = {**profile, "count": 1, "dtype": "uint8", "nodata": NODATA, "compress": "deflate",
           "tiled": True, "blockxsize": 512, "blockysize": 512}  # fmt: skip
    with rasterio.open(out_path, "w", **out) as dst:
        dst.write(mosaic, 1)
        dst.set_band_description(1, f"TU Wien flood {stamp}: 0 no flood, 1 flood, 255 no data")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tuwien", type=Path, default=Path("data/raw/tuwien/FLOOD-HM-MASKED"))
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/sindh/kurosiwo_labels.tif"))  # fmt: skip
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    adm2 = Path("data/raw/basemap/geoBoundaries-PAK-ADM2.geojson")
    parser.add_argument("--adm2", type=Path, default=adm2)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()

    with rasterio.open(args.labels) as lab:
        profile = {"driver": "GTiff", "height": lab.height, "width": lab.width,
                   "transform": lab.transform, "crs": lab.crs}  # fmt: skip
    tw_paths = {d: tuwien_on_grid(args, d, profile) for d in DATES}
    h, w = profile["height"], profile["width"]
    districts = district_raster(args.study_area, args.adm2, h, w, profile["transform"])
    row_km2 = row_pixel_areas_m2(profile["transform"], h) / 1e6

    names = ("tuwien", *METHODS)
    conf = {"tuwien_area": [], "full": []}  # per block: [method, TP FP FN TN] (11 Sep)
    area_rows = {d: {} for d in DATES}  # accumulated km²
    srcs = {"labels": rasterio.open(args.labels)}
    for d in (*DATES, BEFORE):
        for m in METHODS:
            path, band = water_band(args.maps, d, m)
            srcs[(d, m)] = (rasterio.open(path), band)
    for d in DATES:
        srcs[(d, "tuwien")] = (rasterio.open(tw_paths[d]), 1)

    def add(store: dict, key: str, value: float) -> None:
        store[key] = store.get(key, 0.0) + value

    try:
        for t in tiles(h, w, BLOCK, 0):
            rows, cols = t.core.toslices()
            zone = districts[rows, cols] > 0
            if not zone.any():
                continue
            label = srcs["labels"].read(1, window=t.core)
            area = np.broadcast_to(row_km2[rows][:, None], label.shape)
            before = {m: srcs[(BEFORE, m)][0].read(srcs[(BEFORE, m)][1], window=t.core)
                      for m in METHODS}  # fmt: skip
            for d in DATES:
                src, band = srcs[(d, "tuwien")]
                tw = src.read(band, window=t.core)
                preds = {m: srcs[(d, m)][0].read(srcs[(d, m)][1], window=t.core)
                         for m in METHODS}  # fmt: skip
                acc = area_rows[d]
                tw_ok = zone & (tw != NODATA)
                add(acc, "study_area_km2", float(area[zone].sum()))
                add(acc, "tuwien_mapped_km2", float(area[tw_ok].sum()))
                add(acc, "tuwien_flood_km2", float(area[tw_ok & (tw == 1)].sum()))
                not_perm = label != PERMANENT
                for m, p in preds.items():
                    ok = zone & (p != NODATA)
                    water = ok & (p == 1) & not_perm
                    new = water & (before[m] == 0)
                    add(acc, f"{m}_water_outside_permanent_km2", float(area[water].sum()))
                    add(acc, f"{m}_new_water_km2", float(area[new].sum()))
                    both = ok & tw_ok & not_perm
                    for kind, mask in (("water", water), ("new", new)):
                        inter = both & mask & (tw == 1)
                        union = both & (mask | (tw == 1))
                        add(acc, f"{m}_{kind}_inter", float(area[inter].sum()))
                        add(acc, f"{m}_{kind}_union", float(area[union].sum()))
                if d != TEST:
                    continue
                labelled = zone & (label != NODATA) & (label != PERMANENT)
                if not labelled.any():
                    continue
                wet = label == FLOOD
                all_preds = {"tuwien": tw, **preds}
                for scheme in conf:
                    block = np.zeros((len(names), 4))
                    for i, n in enumerate(names):
                        p = all_preds[n]
                        if scheme == "tuwien_area":
                            ok = labelled & (p != NODATA) & (tw != NODATA)
                            yes = p == 1
                        elif n == "tuwien":
                            ok = labelled
                            yes = tw == 1  # masked pixels read as "no flood"
                        else:
                            ok = labelled & (p != NODATA)
                            yes = p == 1
                        dry = ~wet  # inside `ok` this is the experts' dry ground
                        cells = (wet & yes, dry & yes, wet & ~yes, dry & ~yes)  # TP FP FN TN
                        block[i] = [area[ok & c].sum() for c in cells]
                    conf[scheme].append(block)
    finally:
        for v in srcs.values():
            (v[0] if isinstance(v, tuple) else v).close()

    score_rows, diff_rows = [], []
    for scheme, blocks in conf.items():
        c = np.stack(blocks)  # [block, method, 4]
        ious = bootstrap_pooled_iou(c[..., :3], args.draws, seed=0)
        totals = c.sum(axis=0)
        for i, n in enumerate(names):
            tp, fp, fn, tn = totals[i]
            s = scores(tp, fp, fn, tn)
            lo, hi = np.nanpercentile(ious[:, i], [2.5, 97.5])
            score_rows.append({"date": TEST, "scheme": "flood_only", "pixels": scheme,
                               "method": n, "truth_km2": tp + fn, "pred_km2": tp + fp,
                               "area_error_pct": 100 * (fp - fn) / (tp + fn), **s,
                               "iou_lo": lo, "iou_hi": hi})  # fmt: skip
            if i:
                diff = ious[:, i] - ious[:, 0]
                d_lo, d_hi = np.nanpercentile(diff, [2.5, 97.5])
                diff_rows.append({"date": TEST, "pixels": scheme, "method": n,
                                  "reference": "tuwien",
                                  "iou_difference": s["iou"] - scores(*totals[0])["iou"],
                                  "lo": d_lo, "hi": d_hi,
                                  "share_of_draws_better": float((diff > 0).mean())})  # fmt: skip
    areas = []
    for d, acc in area_rows.items():
        row = {"date": d, "study_area_km2": acc["study_area_km2"],
               "tuwien_mapped_km2": acc["tuwien_mapped_km2"],
               "tuwien_mapped_share": acc["tuwien_mapped_km2"] / acc["study_area_km2"],
               "tuwien_flood_km2": acc["tuwien_flood_km2"]}  # fmt: skip
        for m in METHODS:
            row[f"{m}_water_outside_permanent_km2"] = acc[f"{m}_water_outside_permanent_km2"]
            row[f"{m}_new_water_km2"] = acc[f"{m}_new_water_km2"]
            for kind in ("water", "new"):
                row[f"{m}_{kind}_iou_with_tuwien"] = (acc[f"{m}_{kind}_inter"]
                                                     / acc[f"{m}_{kind}_union"])  # fmt: skip
        areas.append(row)
    # six decimals, so that rounding to three for the text never rounds twice
    pd.DataFrame(score_rows).round(6).to_csv(args.reports / "tuwien_scores.csv", index=False)
    pd.DataFrame(diff_rows).round(6).to_csv(args.reports / "tuwien_differences.csv", index=False)
    table = pd.DataFrame(areas).round(6)
    table.to_csv(args.reports / "tuwien_areas.csv", index=False)
    cols = ["pixels", "method", "iou", "iou_lo", "iou_hi", "precision", "recall",
            "area_error_pct"]  # fmt: skip
    print(pd.DataFrame(score_rows)[cols].round(3).to_string(index=False))
    print(pd.DataFrame(diff_rows).round(3).to_string(index=False))
    print(table.T.to_string())


if __name__ == "__main__":
    main()

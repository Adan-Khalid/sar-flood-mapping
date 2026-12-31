"""How much the tiling changes the TerraMind map of 11 Sep 2022 (a check, not a new result).

The frozen TerraMind maps (EXPERIMENTS.md E7b) were made on a grid of 1,024-pixel tiles that
starts at the top-left pixel, and they show seams along the tile borders (C1). This script
predicts the same date again, with the same frozen model file, on a grid shifted by half a tile
(512 pixels) in both directions, so every old border now runs through the middle of a new
tile. It then scores three maps against the Kuro Siwo outlines, with the same 10 km blocks,
bootstrap draws and seed as scripts/score_sindh.py:

  frozen     the E7b map, as scored there (the check reproduces its IoU)
  shifted    the half-tile grid
  averaged   the mean of both probabilities, water where it is above 0.5; every pixel is then
             seen in two different windows, which is the usual way to hide tile borders

The frozen maps and scores are not changed. Only the "all 11 events" TerraMind model is used.

Outputs:
  data/processed/sindh/2022-09-11_terramind_shift512.tif   band 1 water (0, 1, 255 no data),
                                                           band 2 probability x 250 (not in git)
  reports/sindh/tiling_check.csv       IoU, precision, recall, area error per map and scheme,
                                       and the paired difference against the frozen map
  reports/sindh/tiling_check_run.json  model hash, minutes, pixels that changed class

Usage:
    uv run --group terramind python -I scripts/check_tiling.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

from sarflood.area import row_pixel_areas_m2
from sarflood.evaluation import bootstrap_pooled_iou
from sarflood.metrics import scores
from sarflood.models import load_trained
from sarflood.scene import predict_window, tiles
from sarflood.sindh import MAP_SETS, district_raster

DATE = "2022-09-11"
METHOD = "terramind_final"
TILE, MARGIN, SHIFT = 1024, 64, 512  # as in scripts/map_sindh.py, grid moved by half a tile
NODATA, PROB_SCALE = 255, 250
BLOCK = 1024  # scoring blocks, as in scripts/score_sindh.py
DRY, PERMANENT, FLOOD = 0, 1, 2


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def predict_shifted(args, out_path: Path) -> dict:
    cfg = MAP_SETS["terramind"]
    frozen = json.loads((args.reports / cfg["frozen"]).read_text())["terramind"][METHOD]
    model_path = Path(frozen["file"])
    digest = sha256(model_path)
    if digest != frozen["sha256"]:
        raise SystemExit(f"{model_path} does not match the frozen hash")
    model, norm, _ = load_trained(model_path)
    p_t = frozen["probability_threshold"]
    start, done = time.perf_counter(), 0
    with rasterio.open(args.scenes / f"{DATE}_sigma0_db.tif") as src:
        districts = district_raster(args.study_area, args.adm2, src.height, src.width,
                                    src.transform)  # fmt: skip
        idx = {d: i + 1 for i, d in enumerate(src.descriptions)}
        bands = [idx["Sigma0_VV_db"], idx["Sigma0_VH_db"]]
        profile = {"driver": "GTiff", "height": src.height, "width": src.width, "count": 2,
                   "crs": src.crs, "transform": src.transform, "dtype": "uint8",
                   "nodata": NODATA, "compress": "deflate", "tiled": True, "blockxsize": 512,
                   "blockysize": 512, "BIGTIFF": "IF_SAFER"}  # fmt: skip
        grid = tiles(src.height, src.width, TILE, MARGIN, offset=SHIFT)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.set_band_description(1, f"{METHOD} water, grid shifted {SHIFT} px")
            dst.set_band_description(2, f"{METHOD} probability x {PROB_SCALE}")
            for t in grid:
                shape_hw = (int(t.core.height), int(t.core.width))
                out = np.full((2, *shape_hw), NODATA, dtype="uint8")
                inside = districts[t.core.toslices()] > 0
                if inside.any():
                    data = src.read(bands, window=t.outer, boundless=True, fill_value=0,
                                    masked=True)  # fmt: skip
                    vv, vh = data.astype("float32").filled(np.nan)
                    valid = inside & np.isfinite(vv[t.inner]) & np.isfinite(vh[t.inner])
                    prob = predict_window(model, norm, vv, vh)[t.inner]
                    q = np.rint(np.nan_to_num(prob) * PROB_SCALE).astype("uint8")
                    out[0] = np.where(valid, (prob > p_t).astype("uint8"), NODATA)
                    out[1] = np.where(valid, q, NODATA)
                    done += 1
                    if done % 20 == 0:
                        minutes = (time.perf_counter() - start) / 60
                        print(f"{done} tiles in {minutes:.1f} min", flush=True)
                dst.write(out, window=t.core)
    return {"model_file": model_path.as_posix(), "sha256": digest, "tiles_predicted": done,
            "minutes": round((time.perf_counter() - start) / 60, 1),
            "threads": torch.get_num_threads()}  # fmt: skip


def block_counts(args, shifted_path: Path) -> tuple[np.ndarray, float]:
    """[block, map, label (dry, permanent, flood), prediction (dry, water)] in km²."""
    cfg = MAP_SETS["terramind"]
    band = cfg["methods"].index(METHOD) + 1
    with (
        rasterio.open(args.labels) as lab,
        rasterio.open(args.maps / cfg["water"].format(date=DATE)) as water,
        rasterio.open(args.maps / cfg["probability"].format(date=DATE)) as prob,
        rasterio.open(shifted_path) as shifted,
    ):
        if water.descriptions[band - 1] != METHOD or prob.descriptions[band - 1] != METHOD:
            raise SystemExit("band order of the frozen TerraMind files is not as expected")
        districts = district_raster(args.study_area, args.adm2, lab.height, lab.width,
                                    lab.transform)  # fmt: skip
        row_km2 = row_pixel_areas_m2(lab.transform, lab.height) / 1e6
        blocks, changed = [], 0.0
        for t in tiles(lab.height, lab.width, BLOCK, 0):
            rows, cols = t.core.toslices()
            zone = districts[rows, cols] > 0
            if not zone.any():
                continue
            label = lab.read(1, window=t.core)
            keep = zone & (label != NODATA)
            if not keep.any():
                continue
            frozen_w = water.read(band, window=t.core)
            frozen_q = prob.read(band, window=t.core).astype(np.int32)
            shift_w, shift_q = shifted.read(window=t.core)
            # mean of the two probabilities above 0.5  <=>  sum of the scaled values above 250
            missing = (frozen_q == NODATA) | (shift_q == NODATA)
            avg_w = np.where(missing, NODATA, frozen_q + shift_q.astype(np.int32) > PROB_SCALE)
            area = np.broadcast_to(row_km2[rows][:, None], label.shape)
            table = np.zeros((3, 3, 2))
            for m, pred in enumerate((frozen_w, shift_w, avg_w)):
                ok = keep & (pred != NODATA)
                for lab_value in (DRY, PERMANENT, FLOOD):
                    for p in (0, 1):
                        table[m, lab_value, p] = area[ok & (label == lab_value) & (pred == p)].sum()
            both = zone & (frozen_w != NODATA) & (shift_w != NODATA)
            changed += float(area[both & (frozen_w != shift_w)].sum())
            blocks.append(table)
    return np.stack(blocks), changed


def confusion(t: np.ndarray, scheme: str) -> np.ndarray:
    """TP, FP, FN, TN from tables with trailing axes [label, prediction]."""
    wet = t[..., [PERMANENT, FLOOD], :].sum(axis=-2) if scheme == "all_water" else t[..., FLOOD, :]
    dry = t[..., DRY, :]
    return np.stack([wet[..., 1], dry[..., 1], wet[..., 0], dry[..., 0]], axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=Path, default=Path("data/interim/sentinel1"))
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/sindh/kurosiwo_labels.tif"))  # fmt: skip
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    adm2 = Path("data/raw/basemap/geoBoundaries-PAK-ADM2.geojson")
    parser.add_argument("--adm2", type=Path, default=adm2)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    shifted_path = args.maps / f"{DATE}_terramind_shift{SHIFT}.tif"
    run_path = args.reports / "tiling_check_run.json"
    run = json.loads(run_path.read_text()) if run_path.is_file() else {}
    if not shifted_path.is_file() or "minutes" not in run:  # the report is written last
        run = {"date": DATE, "method": METHOD, "shift_px": SHIFT, "tile": TILE,
               "margin": MARGIN, **predict_shifted(args, shifted_path)}  # fmt: skip
        run_path.write_text(json.dumps(run, indent=1) + "\n")

    per_block, changed = block_counts(args, shifted_path)
    names = ("frozen", "shifted", "averaged")
    rows = []
    for scheme in ("all_water", "flood_only"):
        conf = confusion(per_block, scheme)  # [block, map, 4]
        ious = bootstrap_pooled_iou(conf[..., :3], args.draws, seed=0)
        for m, name in enumerate(names):
            tp, fp, fn, tn = conf[:, m].sum(axis=0)
            s = scores(tp, fp, fn, tn)
            lo, hi = np.nanpercentile(ious[:, m], [2.5, 97.5])
            diff = ious[:, m] - ious[:, 0]
            d_lo, d_hi = np.nanpercentile(diff, [2.5, 97.5])
            truth, pred = tp + fn, tp + fp
            rows.append({"date": DATE, "scheme": scheme, "map": name, "iou": s["iou"],
                         "iou_lo": lo, "iou_hi": hi, "precision": s["precision"],
                         "recall": s["recall"], "area_error_pct": 100 * (pred - truth) / truth,
                         "iou_minus_frozen": s["iou"] - scores(*conf[:, 0].sum(axis=0))["iou"],
                         "diff_lo": d_lo, "diff_hi": d_hi})  # fmt: skip
    table = pd.DataFrame(rows).round(4)
    table.to_csv(args.reports / "tiling_check.csv", index=False)
    run["km2_changed_class_frozen_vs_shifted"] = round(changed, 1)
    run_path.write_text(json.dumps(run, indent=1) + "\n")
    print(table.to_string(index=False))
    print(f"area that changed class between the two grids: {changed:.1f} km²")


if __name__ == "__main__":
    main()

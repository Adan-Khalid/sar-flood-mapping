"""Map water on the Sindh scenes with frozen models and thresholds, then add up km² per district.

Nothing here is tuned on Sindh data. Maps come in sets (sarflood.sindh.MAP_SETS), each frozen
on its own: before the first map of a set, its settings are written to reports/sindh/ (the
thresholds and the SHA-256 of each model file), and every later run checks they have not
changed. A set added later never touches the maps or settings of an earlier one.

Set "main" (--set main, the default):
  vh_otsu_lee             Otsu threshold of the study-area histogram of Lee-filtered VH, per date
                          (no labels: the scene-level version of the per-event Otsu baseline)
  vh_tuned                one VH threshold tuned on all 11 Sen1Floods11 events
  vh_tuned_lee            the same after the 7 x 7 Lee filter (ENL 4.4)
  unet_final              U-Net trained on all 11 events (models/unet_resnet34_final/final.pt)
  unet_final_no_pakistan  the same without the Pakistan 2017 chips (a check, D14)
Set "terramind" (--set terramind, needs the optional terramind dependency group):
  terramind_final, terramind_final_no_pakistan   TerraMind 1.0 base, same two training sets

Per date and set, in data/processed/sindh/ (not in git): a water map (one band per method:
1 water, 0 dry, 255 no data or outside) and a probability map (one band per network:
probability x 250, 255 no data or outside); file names in MAP_SETS. Run reports in
reports/sindh/.

Then, from the saved maps of every set that covers all dates (so every number can be
recomputed from them):
  reports/sindh/water_km2.csv      water km² per date, method and district
  reports/sindh/new_water_km2.csv  km² that is water on the date but dry on 26 May (same method)

Usage:
    uv run python -I scripts/map_sindh.py --dates 2022-05-26 2022-08-30 2022-09-11
    uv run --group terramind python -I scripts/map_sindh.py --set terramind \
        --dates 2022-09-11 2022-05-26 2022-08-30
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
from sarflood.models import load_trained
from sarflood.scene import predict_window, tiles
from sarflood.sindh import DISTRICTS, MAP_SETS, available_sets, district_raster
from sarflood.speckle import db_to_linear, lee_filter, linear_to_db
from sarflood.threshold import best_threshold, histogram_db, otsu_from_histogram

LEE_SIZE, LEE_ENL = 7, 4.4
TILE, MARGIN = 1024, 64
NODATA = 255
PROB_SCALE = 250
BEFORE = "2022-05-26"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_settings(path: Path, cfg: dict, models: Path, pooled_csv: Path) -> dict:
    """Write a set's settings the first time; afterwards refuse to run if anything changed."""
    nets = {}
    for method, name in cfg["models"].items():
        _, _, config = load_trained(models / name)
        nets[method] = {
            "file": f"{models.as_posix()}/{name}",
            "sha256": sha256(models / name),
            "probability_threshold": config["threshold"],
        }
    settings = {cfg["models_key"]: nets, "tiles": {"size": TILE, "margin": MARGIN}}
    if cfg["thresholds"]:
        pooled = pd.read_csv(pooled_csv)
        thresholds = {}
        for variant in ("vh", "vh_lee"):
            water = pooled[f"{variant}_water"].to_numpy()
            dry = pooled[f"{variant}_dry"].to_numpy()
            t, iou = best_threshold(water, dry)
            thresholds[variant] = {"db": round(t, 2), "iou_on_all_labelled_chips": round(iou, 4)}
        settings |= {
            "thresholds_db": thresholds,
            "thresholds_tuned_on": f"{pooled_csv.as_posix()} (all 446 hand-labelled chips, "
            "11 events)",
            "rule": "water if value < threshold; U-Net: water if probability > threshold",
            "lee_filter": {"size": LEE_SIZE, "enl": LEE_ENL},
            "otsu": "per date, on the 0.1 dB histogram of Lee-filtered VH inside the study area",
        }
    else:
        settings["rule"] = "water if probability > threshold"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != settings:
            raise SystemExit(
                f"settings differ from {path}; the Sindh maps must use frozen settings"
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
        print(f"Froze settings in {path}")
    return settings


def read_bands(src, window, names) -> tuple[np.ndarray, np.ndarray]:
    """VV and VH in dB for a window (may reach outside the scene); no data as NaN."""
    idx = {d: i + 1 for i, d in enumerate(src.descriptions)}
    data = src.read(
        [idx[n] for n in names], window=window, boundless=True, fill_value=0, masked=True
    )
    data = data.astype("float32").filled(np.nan)
    return data[0], data[1]


def lee_db(vh_db: np.ndarray) -> np.ndarray:
    return linear_to_db(lee_filter(db_to_linear(vh_db), LEE_SIZE, LEE_ENL)).astype("float32")


def otsu_for_date(src, scene_tiles, districts) -> float:
    """Pass 1: histogram of Lee-filtered VH inside the study area, then Otsu."""
    hist = None
    for t in scene_tiles:
        inside = districts[t.core.toslices()] > 0
        if not inside.any():
            continue
        vv, vh = read_bands(src, t.outer, ("Sigma0_VV_db", "Sigma0_VH_db"))
        vh_lee = lee_db(vh)[t.inner]
        keep = inside & np.isfinite(vv[t.inner]) & np.isfinite(vh_lee)
        h = histogram_db(vh_lee[keep])
        hist = h if hist is None else hist + h
    return otsu_from_histogram(hist)


def map_date(date: str, args, cfg: dict, settings: dict, models: dict) -> None:
    tif = args.scenes / f"{date}_sigma0_db.tif"
    water_path = args.out / cfg["water"].format(date=date)
    prob_path = args.out / cfg["probability"].format(date=date)
    methods = cfg["methods"]
    start = time.perf_counter()
    with rasterio.open(tif) as src:
        districts = district_raster(
            args.study_area, args.adm2, src.height, src.width, src.transform
        )
        scene_tiles = tiles(src.height, src.width, TILE, MARGIN)
        t_otsu = None
        if cfg["thresholds"]:
            t_vh = settings["thresholds_db"]["vh"]["db"]
            t_lee = settings["thresholds_db"]["vh_lee"]["db"]
            t_otsu = otsu_for_date(src, scene_tiles, districts)
            print(f"{date}: Otsu threshold {t_otsu:.1f} dB (Lee VH, study area)", flush=True)
        profile = {
            "driver": "GTiff",
            "height": src.height,
            "width": src.width,
            "crs": src.crs,
            "transform": src.transform,
            "dtype": "uint8",
            "nodata": NODATA,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "BIGTIFF": "IF_SAFER",
        }
        args.out.mkdir(parents=True, exist_ok=True)
        done = 0
        with (
            rasterio.open(water_path, "w", count=len(methods), **profile) as water_out,
            rasterio.open(prob_path, "w", count=len(models), **profile) as prob_out,
        ):
            for i, name in enumerate(methods, start=1):
                water_out.set_band_description(i, name)
            for i, name in enumerate(models, start=1):
                prob_out.set_band_description(i, name)
            for t in scene_tiles:
                inside = districts[t.core.toslices()] > 0
                shape_hw = (int(t.core.height), int(t.core.width))
                water = np.full((len(methods), *shape_hw), NODATA, dtype="uint8")
                prob_q = np.full((len(models), *shape_hw), NODATA, dtype="uint8")
                if inside.any():
                    vv, vh = read_bands(src, t.outer, ("Sigma0_VV_db", "Sigma0_VH_db"))
                    valid = inside & np.isfinite(vv[t.inner]) & np.isfinite(vh[t.inner])
                    rules = {}
                    if cfg["thresholds"]:
                        vh_lee = lee_db(vh)[t.inner]
                        rules = {
                            "vh_otsu_lee": vh_lee < t_otsu,
                            "vh_tuned": vh[t.inner] < t_vh,
                            "vh_tuned_lee": vh_lee < t_lee,
                        }
                    for k, (method, (model, norm, p_t)) in enumerate(models.items()):
                        prob = predict_window(model, norm, vv, vh)[t.inner]
                        rules[method] = prob > p_t
                        q = np.rint(np.nan_to_num(prob) * PROB_SCALE).astype("uint8")
                        prob_q[k] = np.where(valid, q, NODATA)
                    for k, method in enumerate(methods):
                        water[k] = np.where(valid, rules[method].astype("uint8"), NODATA)
                    done += 1
                    if done % 20 == 0:
                        minutes = (time.perf_counter() - start) / 60
                        print(f"{date}: {done} tiles in {minutes:.1f} min", flush=True)
                water_out.write(water, window=t.core)
                prob_out.write(prob_q, window=t.core)
    minutes = round((time.perf_counter() - start) / 60, 1)
    run = {
        "date": date,
        "input": tif.as_posix(),
        "otsu_threshold_db": None if t_otsu is None else round(t_otsu, 2),
        "tiles_with_study_area": done,
        "tiles_total": len(scene_tiles),
        "minutes": minutes,
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }
    if not cfg["thresholds"]:
        run.pop("otsu_threshold_db")
    (args.reports / cfg["run"].format(date=date)).write_text(json.dumps(run, indent=1) + "\n")
    print(f"{date}: mapped in {minutes} min", flush=True)


def summarise(dates: list[str], args) -> None:
    """Water and new water (dry on 26 May, water on the date) in km², from the saved maps of
    every set that covers all dates."""
    sets = available_sets(args.out, dates, args.reports)
    if not sets:
        raise SystemExit("no set of maps covers all dates")
    files = [(s, m) for s in sets for m in MAP_SETS[s]["methods"]]
    first = args.out / MAP_SETS[sets[0]]["water"].format(date=dates[0])
    with rasterio.open(first) as ref:
        districts = district_raster(
            args.study_area, args.adm2, ref.height, ref.width, ref.transform
        )
        scene_tiles = tiles(ref.height, ref.width, TILE, 0)
        transform, height = ref.transform, ref.height
    row_km2 = row_pixel_areas_m2(transform, height) / 1e6
    names = ("Study area", *DISTRICTS)
    shape3 = (len(dates), len(files), len(names))
    mapped, water, new = np.zeros(shape3), np.zeros(shape3), np.zeros(shape3)
    sources = {
        (s, d): rasterio.open(args.out / MAP_SETS[s]["water"].format(date=d))
        for s in sets
        for d in dates
    }
    has_before = BEFORE in dates
    try:
        for t in scene_tiles:
            rows, cols = t.core.toslices()
            ids = districts[rows, cols]
            if not (ids > 0).any():
                continue
            area = np.broadcast_to(row_km2[rows][:, None], ids.shape)
            zones = [ids > 0] + [ids == i + 1 for i in range(len(DISTRICTS))]
            maps = {key: src.read(window=t.core) for key, src in sources.items()}
            for d, date in enumerate(dates):
                for f, (s, method) in enumerate(files):
                    band = MAP_SETS[s]["methods"].index(method)
                    now = maps[(s, date)][band]
                    ok, wet = now != NODATA, now == 1
                    dry_before = maps[(s, BEFORE)][band] == 0 if has_before else None
                    for z, zone in enumerate(zones):
                        mapped[d, f, z] += area[zone & ok].sum()
                        water[d, f, z] += area[zone & wet].sum()
                        if dry_before is not None:
                            new[d, f, z] += area[zone & wet & dry_before].sum()
    finally:
        for src in sources.values():
            src.close()
    water_rows, new_rows = [], []
    for d, date in enumerate(dates):
        for f, (_, method) in enumerate(files):
            for z, zone in enumerate(names):
                base = {"date": date, "method": method, "zone": zone}
                share = water[d, f, z] / mapped[d, f, z] if mapped[d, f, z] > 0 else np.nan
                water_rows.append(
                    base
                    | {
                        "mapped_km2": round(mapped[d, f, z], 1),
                        "water_km2": round(water[d, f, z], 1),
                        "water_share": round(share, 4),
                    }
                )
                if has_before and date != BEFORE:
                    new_rows.append(base | {"new_water_km2": round(new[d, f, z], 1)})
    pd.DataFrame(water_rows).to_csv(args.reports / "water_km2.csv", index=False)
    print(pd.DataFrame(water_rows).query("zone == 'Study area'").to_string(index=False))
    if new_rows:
        pd.DataFrame(new_rows).to_csv(args.reports / "new_water_km2.csv", index=False)
        print(pd.DataFrame(new_rows).query("zone == 'Study area'").to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--set", default="main", choices=sorted(MAP_SETS))
    parser.add_argument("--scenes", type=Path, default=Path("data/interim/sentinel1"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--models", type=Path, default=None, help="default: the set's folder")
    parser.add_argument(
        "--pooled", type=Path, default=Path("reports/baselines/pooled_histograms.csv")
    )
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    parser.add_argument(
        "--adm2", type=Path, default=Path("data/raw/basemap/geoBoundaries-PAK-ADM2.geojson")
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="map again even if maps exist")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.reports.mkdir(parents=True, exist_ok=True)
    cfg = MAP_SETS[args.set]
    models_dir = args.models or Path(cfg["models_dir"])

    settings = frozen_settings(args.reports / cfg["frozen"], cfg, models_dir, args.pooled)
    if cfg["thresholds"]:
        print(json.dumps(settings["thresholds_db"]), flush=True)
    models = {}
    for method, name in cfg["models"].items():
        model, norm, _ = load_trained(models_dir / name)
        p_t = settings[cfg["models_key"]][method]["probability_threshold"]
        models[method] = (model, norm, p_t)
    for date in args.dates:
        # A date is done only when its run report exists: the report is written last, so maps
        # left half-written by an interrupted run are made again instead of being used.
        report = args.reports / cfg["run"].format(date=date)
        if report.is_file() and not args.force:
            print(f"{date}: {args.set} maps complete ({report.name}), skipping (--force to redo)")
            continue
        map_date(date, args, cfg, settings, models)
    summarise(sorted(args.dates), args)


if __name__ == "__main__":
    main()

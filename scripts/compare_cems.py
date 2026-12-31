"""Score the 30 Aug 2022 maps against the Copernicus EMS flood outlines for Larkana (E9).

The Copernicus EMS delineation EMSR629 AOI01 was drawn on SPOT-6/7 optical images of 30 Aug
2022, the same day as the orbit-78 radar pass, by different people from a different sensor
than the Kuro Siwo outlines. Rules fixed in docs/DECISIONS.md D28 before any score:

- area: inside the area of interest, outside "Not Analysed" footprints, on mapped pixels;
- permanent water left out where the CEMS hydrography layer (lakes, rivers) or the Kuro Siwo
  permanent-water layer marks it; flood is the CEMS observed flood layer;
- polygons rasterised on the 10 m grid by pixel centre; areas in km² on the ellipsoid;
- "full": TU Wien's masked pixels count as no flood; "tuwien_area": only pixels TU Wien maps;
- blocks of 256 pixels (512 as a check), 10,000 draws, seed 0, paired against TU Wien.

`--check-only` computes TU Wien's CSI first (published: 80.2 %, Roth et al. 2023, Table 2), so
the scoring code is checked before any of my maps is scored.

Control added after the CEMS scores were seen (D28): the same pixels scored against the Kuro
Siwo outlines on 30 Aug and 11 Sep, to tell an effect of the reference from one of the area.

Outputs in reports/sindh/: cems_check.csv, and without --check-only also cems_scores.csv,
cems_differences.csv, cems_aoi_kurosiwo_scores.csv, cems_aoi_kurosiwo_differences.csv and
cems_aoi_areas.csv (flooded km² of every map and reference on the common pixels).

Usage:
    uv run python -I scripts/compare_cems.py --check-only
    uv run python -I scripts/compare_cems.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

from sarflood.area import row_pixel_areas_m2
from sarflood.evaluation import bootstrap_pooled_iou
from sarflood.metrics import scores
from sarflood.sindh import water_band

DATE = "2022-08-30"
METHODS = ("vh_tuned_lee", "unet_final", "terramind_final")
NODATA, PERMANENT, FLOOD = 255, 1, 2
PUBLISHED_CSI = 0.802  # Roth et al. 2023, Table 2, Larkana
PERMANENT_CLASSES = ("BH080-Lake", "BH140-River")


def layer(folder: Path, name: str) -> gpd.GeoDataFrame:
    return gpd.read_file(next(folder.glob(f"*_{name}_r1_v2.shp")))


def burn(geoms, shape, transform) -> np.ndarray:
    """Pixel-centre rasterisation of polygons to a boolean mask."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return rasterize(((g, 1) for g in geoms), out_shape=shape, transform=transform,
                     fill=0, dtype="uint8").astype(bool)  # fmt: skip


def confusion(truth: np.ndarray, pred: np.ndarray, ok: np.ndarray, area: np.ndarray) -> list:
    """TP, FP, FN, TN in km² over the pixels in ok."""
    cells = (truth & pred, ~truth & pred, truth & ~pred, ~truth & ~pred)
    return [float(area[ok & c].sum()) for c in cells]


def block_counts(truth, preds, oks, area, size: int) -> np.ndarray:
    """Confusion areas per block of size x size pixels: array (blocks, methods, 4)."""
    h, w = truth.shape
    out = []
    for r in range(0, h, size):
        for c in range(0, w, size):
            sl = (slice(r, r + size), slice(c, c + size))
            if not any(ok[sl].any() for ok in oks):
                continue
            pairs = zip(preds, oks, strict=True)
            out.append([confusion(truth[sl], p[sl], ok[sl], area[sl]) for p, ok in pairs])
    return np.asarray(out)


def evaluate(truth, preds, base, tw_ok, area, draws: int, tags: dict) -> tuple[list, list]:
    """Scores with block-bootstrap intervals, and paired differences against TU Wien.

    preds[0] is TU Wien's map. "full" scores every pixel in base (TU Wien's masked pixels read
    as no flood); "tuwien_area" only the pixels TU Wien maps. Blocks of 256 and 512 pixels.
    """
    names = ("tuwien", *METHODS)
    score_rows, diff_rows = [], []
    for pixels in ("full", "tuwien_area"):
        ok = base & tw_ok if pixels == "tuwien_area" else base
        for size in (256, 512):
            c = block_counts(truth, preds, [ok] * len(names), area, size)
            ious = bootstrap_pooled_iou(c[..., :3], draws, seed=0)
            totals = c.sum(axis=0)
            for i, n in enumerate(names):
                tp, fp, fn, tn = totals[i]
                s = scores(tp, fp, fn, tn)
                lo, hi = np.nanpercentile(ious[:, i], [2.5, 97.5])
                score_rows.append({**tags, "scheme": "flood_only", "pixels": pixels,
                                   "block_px": size, "blocks": len(c), "method": n,
                                   "truth_km2": tp + fn, "pred_km2": tp + fp,
                                   "area_error_pct": 100 * (fp - fn) / (tp + fn), **s,
                                   "iou_lo": lo, "iou_hi": hi})  # fmt: skip
                if i:
                    diff = ious[:, 0] - ious[:, i]
                    d_lo, d_hi = np.nanpercentile(diff, [2.5, 97.5])
                    better = float((diff > 0).mean())
                    diff_rows.append({**tags, "pixels": pixels, "block_px": size,
                                      "blocks": len(c), "comparison": f"tuwien minus {n}",
                                      "iou_difference": scores(*totals[0])["iou"] - s["iou"],
                                      "lo": d_lo, "hi": d_hi,
                                      "share_of_draws_tuwien_better": better})  # fmt: skip
    return score_rows, diff_rows


def show(score_rows: list, diff_rows: list) -> None:
    cols = ["date", "pixels", "block_px", "method", "iou", "iou_lo", "iou_hi", "precision",
            "recall", "area_error_pct"]  # fmt: skip
    print(pd.DataFrame(score_rows)[cols].round(3).to_string(index=False))
    print(pd.DataFrame(diff_rows).round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cems", type=Path, default=Path("data/raw/cems/EMSR629_AOI01_DEL"))
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--labels", type=Path,
                        default=Path("data/processed/sindh/kurosiwo_labels.tif"))  # fmt: skip
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    aoi = layer(args.cems, "areaOfInterestA")
    with rasterio.open(args.labels) as lab:
        crs = lab.crs
        win = from_bounds(*aoi.to_crs(crs).total_bounds, transform=lab.transform)
        win = win.round_offsets().round_lengths()
        transform = lab.window_transform(win)
        kurosiwo = lab.read(1, window=win)
    shape = kurosiwo.shape
    area = np.broadcast_to(row_pixel_areas_m2(transform, shape[0])[:, None] / 1e6, shape)

    inside = burn(aoi.to_crs(crs).geometry, shape, transform)
    flood = burn(layer(args.cems, "observedEventA").to_crs(crs).geometry, shape, transform)
    hydro = layer(args.cems, "hydrographyA").to_crs(crs)
    cems_perm = burn(hydro[hydro["obj_type"].isin(PERMANENT_CLASSES)].geometry, shape, transform)
    foot = layer(args.cems, "imageFootprintA").to_crs(crs)
    not_analysed = burn(foot[foot["obj_type"] == "Not Analysed"].geometry, shape, transform)
    permanent = cems_perm | (kurosiwo == PERMANENT)
    zone = inside & ~not_analysed & ~permanent

    with rasterio.open(args.maps / f"{DATE}_tuwien_flood.tif") as src:
        tw = src.read(1, window=win)
    maps = {}
    for m in METHODS:
        path, band = water_band(args.maps, DATE, m)
        with rasterio.open(path) as src:
            maps[m] = src.read(band, window=win)
    mapped = np.logical_and.reduce([p != NODATA for p in maps.values()])
    tw_ok = tw != NODATA

    summary = {
        "aoi_km2": float(area[inside].sum()),
        "not_analysed_km2": float(area[inside & not_analysed].sum()),
        "permanent_km2": float(area[inside & permanent].sum()),
        "scored_full_km2": float(area[zone & mapped].sum()),
        "scored_tuwien_area_km2": float(area[zone & mapped & tw_ok].sum()),
        "cems_flood_km2": float(area[zone & mapped & flood].sum()),
    }

    # the check first: TU Wien against the CEMS outlines, as Roth et al. did
    check_rows = []
    for pixels, ok in (("full", zone & mapped), ("tuwien_area", zone & mapped & tw_ok)):
        s = scores(*confusion(flood, tw == 1, ok, area))
        check_rows.append({"pixels": pixels, "tuwien_csi": s["iou"], "published_csi": PUBLISHED_CSI,
                           "difference_points": 100 * (s["iou"] - PUBLISHED_CSI),
                           "within_5_points": abs(s["iou"] - PUBLISHED_CSI) <= 0.05,
                           "precision": s["precision"], "recall": s["recall"],
                           **summary})  # fmt: skip
    check = pd.DataFrame(check_rows).round(6)
    check.to_csv(args.reports / "cems_check.csv", index=False)
    print(check.T.to_string())
    if args.check_only:
        return

    preds = [tw == 1, *[maps[m] == 1 for m in METHODS]]
    score_rows, diff_rows = evaluate(flood, preds, zone & mapped, tw_ok, area, args.draws,
                                     {"date": DATE, "reference": "cems_emsr629_aoi01"})  # fmt: skip
    # six decimals, so that rounding to three for the text never rounds twice
    pd.DataFrame(score_rows).round(6).to_csv(args.reports / "cems_scores.csv", index=False)
    pd.DataFrame(diff_rows).round(6).to_csv(args.reports / "cems_differences.csv", index=False)
    show(score_rows, diff_rows)

    # Control added after the CEMS scores were seen (D28): the same pixels against the Kuro
    # Siwo outlines, to tell an effect of the reference from an effect of the area.
    labelled = kurosiwo != NODATA
    ks_rows, ks_diffs, area_rows = [], [], []
    common = zone & mapped & labelled
    ks_flood = kurosiwo == FLOOD
    inter, union = (
        float(area[common & flood & ks_flood].sum()),
        float(area[common & (flood | ks_flood)].sum()),
    )
    area_rows.append({"date": "both", "map": "cems_vs_kurosiwo_iou", "km2": inter / union})
    area_rows.append({"date": DATE, "map": "cems_flood", "km2": float(area[common & flood].sum())})
    area_rows.append(
        {"date": "unknown", "map": "kurosiwo_flood", "km2": float(area[common & ks_flood].sum())}
    )
    for date in (DATE, "2022-09-11"):
        with rasterio.open(args.maps / f"{date}_tuwien_flood.tif") as src:
            tw_d = src.read(1, window=win)
        maps_d = {}
        for m in METHODS:
            path, band = water_band(args.maps, date, m)
            with rasterio.open(path) as src:
                maps_d[m] = src.read(band, window=win)
        mapped_d = np.logical_and.reduce([p != NODATA for p in maps_d.values()])
        preds_d = [tw_d == 1, *[maps_d[m] == 1 for m in METHODS]]
        for name, p in zip(("tuwien", *METHODS), preds_d, strict=True):
            # flooded km² on the common pixels (TU Wien's masked pixels read as no flood)
            area_rows.append({"date": date, "map": name, "km2": float(area[common & p].sum())})
        rows, diffs = evaluate(kurosiwo == FLOOD, preds_d, zone & mapped_d & labelled,
                               tw_d != NODATA, area, args.draws,
                               {"date": date, "reference": "kurosiwo_in_cems_aoi"})  # fmt: skip
        ks_rows += rows
        ks_diffs += diffs
    pd.DataFrame(ks_rows).round(6).to_csv(args.reports / "cems_aoi_kurosiwo_scores.csv",
                                          index=False)  # fmt: skip
    pd.DataFrame(ks_diffs).round(6).to_csv(args.reports / "cems_aoi_kurosiwo_differences.csv",
                                           index=False)  # fmt: skip
    show(ks_rows, ks_diffs)
    areas = pd.DataFrame(area_rows).round(6)
    areas.to_csv(args.reports / "cems_aoi_areas.csv", index=False)
    print(areas.to_string(index=False))


if __name__ == "__main__":
    main()

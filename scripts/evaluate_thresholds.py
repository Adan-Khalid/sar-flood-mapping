"""Classic threshold baselines on Sen1Floods11, scored on each flood event left out in turn.

Methods (water = backscatter below the threshold):
  otsu_chip    Otsu threshold computed on each chip by itself (no labels used)
  otsu_event   Otsu on the pooled histogram of all chips of the event, like thresholding a scene
  tuned        one fixed threshold chosen to maximise water IoU on the 10 training events
  *_lee        the same after a 7 x 7 Lee filter (ENL 4.4) on linear intensity
  dataset_otsu the dataset authors' own Otsu labels (S1OtsuLabelHand), as a reference
Each runs on VV and on VH. Scores pool all pixels of an event (see sarflood/metrics.py).
Also scored on the official split, only to compare with published numbers.

Usage:
    uv run python -I scripts/evaluate_thresholds.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

from sarflood.area import row_pixel_areas_m2
from sarflood.evaluation import summarise
from sarflood.sen1floods11 import EVENTS, layer_path, load_chip, read_split_ids
from sarflood.speckle import db_to_linear, lee_filter, linear_to_db
from sarflood.splits import check_folds, leave_one_event_out
from sarflood.threshold import (
    EDGES,
    best_threshold,
    counts_below,
    histogram_db,
    otsu_from_histogram,
)

LEE_SIZE, LEE_ENL = 7, 4.4
VARIANTS = ("vv", "vh", "vv_lee", "vh_lee")


def chip_histograms(root: Path, cid: str) -> dict:
    """Histograms of every band variant: all finite pixels, labelled water, labelled dry."""
    chip = load_chip(root, cid)
    valid = chip.valid
    row_m2 = row_pixel_areas_m2(chip.transform, chip.vv.shape[0])
    area = np.broadcast_to(row_m2[:, None], valid.shape)
    water, dry = valid & (chip.label == 1), valid & (chip.label == 0)
    out = {"chip_id": cid, "event": chip.event}
    bands = {"vv": chip.vv, "vh": chip.vh}
    for name in ("vv", "vh"):
        filtered = lee_filter(db_to_linear(bands[name]), LEE_SIZE, LEE_ENL)
        bands[f"{name}_lee"] = linear_to_db(filtered)
    for name in VARIANTS:
        x = bands[name]
        out[f"{name}_all"] = histogram_db(x)
        out[f"{name}_water"] = histogram_db(x[water])
        out[f"{name}_dry"] = histogram_db(x[dry])
        out[f"{name}_water_m2"] = histogram_db(x[water], weights=area[water])
        out[f"{name}_dry_m2"] = histogram_db(x[dry], weights=area[dry])
    # The dataset authors' Otsu labels: -1 (no data) is counted as "not water".
    with rasterio.open(layer_path(root, "S1OtsuLabelHand", cid)) as src:
        theirs = src.read(1) == 1
    out["dataset_otsu"] = {
        "tp": float((theirs & water).sum()),
        "fp": float((theirs & dry).sum()),
        "fn": float((~theirs & water).sum()),
        "tn": float((~theirs & dry).sum()),
        "pred_m2": float(area[theirs & valid].sum()),
    }
    out["label_water_m2"] = float(area[water].sum())
    return out


def apply_threshold(h: dict, variant: str, t: float) -> dict:
    """Confusion counts and predicted water area for one chip and one threshold."""
    tp = counts_below(h[f"{variant}_water"], t)
    fp = counts_below(h[f"{variant}_dry"], t)
    pred_m2 = counts_below(h[f"{variant}_water_m2"], t) + counts_below(h[f"{variant}_dry_m2"], t)
    return {
        "tp": tp,
        "fp": fp,
        "fn": float(h[f"{variant}_water"].sum()) - tp,
        "tn": float(h[f"{variant}_dry"].sum()) - fp,
        "pred_m2": pred_m2,
    }


def per_chip_results(hists: list[dict], method: str, variant: str, threshold_of) -> list[dict]:
    rows = []
    for h in hists:
        if method == "dataset_otsu":
            r = dict(h["dataset_otsu"])
            t = np.nan
        else:
            t = threshold_of(h)
            r = apply_threshold(h, variant, t)
        r.update(chip_id=h["chip_id"], event=h["event"], threshold_db=t)
        r["label_m2"] = h["label_water_m2"]
        rows.append(r)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--out", type=Path, default=Path("reports/baselines"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    chip_ids = sorted(pd.read_csv("reports/data/chip_stats.csv")["chip_id"])
    folds = leave_one_event_out(chip_ids)
    check_folds(folds, chip_ids)
    fold_rows = [
        {"fold": f.test_event, "chip_id": c, "role": role}
        for f in folds
        for role, ids in (("train", f.train), ("valid", f.valid), ("test", f.test))
        for c in ids
    ]
    Path("reports/splits").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv("reports/splits/loeo_folds.csv", index=False)

    hists = [chip_histograms(args.root, c) for c in tqdm(chip_ids, unit="chip")]
    by_id = {h["chip_id"]: h for h in hists}

    # Pooled histograms of all 446 labelled chips (pixel counts), for the histogram figure.
    pooled = {"edge_low_db": EDGES[:-1], "edge_high_db": EDGES[1:]}
    for variant in VARIANTS:
        for part in ("water", "dry"):
            pooled[f"{variant}_{part}"] = sum(h[f"{variant}_{part}"] for h in hists)
    pd.DataFrame(pooled).to_csv(args.out / "pooled_histograms.csv", index=False)

    per_event, per_chip, thresholds = [], [], []
    for variant in VARIANTS:
        # Unsupervised: per chip, and per event (pooled histogram of the event's chips).
        per_chip_t = {h["chip_id"]: otsu_from_histogram(h[f"{variant}_all"]) for h in hists}
        event_t = {}
        for event in EVENTS:
            pooled = sum(h[f"{variant}_all"] for h in hists if h["event"] == event)
            event_t[event] = otsu_from_histogram(pooled)
        # Supervised: one threshold per fold, tuned on the training events (train + valid chips).
        fold_t = {}
        for f in folds:
            train = [by_id[c] for c in f.train + f.valid]
            t, iou = best_threshold(
                sum(h[f"{variant}_water"] for h in train), sum(h[f"{variant}_dry"] for h in train)
            )
            fold_t[f.test_event] = t
            thresholds.append(
                {"band": variant, "fold": f.test_event, "tuned_db": t, "train_iou": iou}
            )
        methods = {
            "otsu_chip": lambda h, d=per_chip_t: d[h["chip_id"]],
            "otsu_event": lambda h, d=event_t: d[h["event"]],
            "tuned": lambda h, d=fold_t: d[h["event"]],
        }
        for method, rule in methods.items():
            rows = per_chip_results(hists, method, variant, rule)
            for r in rows:
                r.update(method=method, band=variant)
            per_chip += rows
            for event in EVENTS:
                event_rows = [r for r in rows if r["event"] == event]
                per_event.append(summarise(event_rows, method, variant, event))
        for event in EVENTS:
            thresholds.append({"band": variant, "fold": event, "otsu_event_db": event_t[event]})
    rows = per_chip_results(hists, "dataset_otsu", "vh", None)
    for r in rows:
        r.update(method="dataset_otsu", band="vh")
    per_chip += rows
    for event in EVENTS:
        per_event.append(
            summarise([r for r in rows if r["event"] == event], "dataset_otsu", "vh", event)
        )

    per_event_df = pd.DataFrame(per_event)
    per_event_df.to_csv(args.out / "loeo_per_event.csv", index=False)
    chips_df = pd.DataFrame(per_chip).drop(columns=["tn"])
    chips_df.to_csv(args.out / "per_chip.csv", index=False, float_format="%.4f")
    pd.DataFrame(thresholds).to_csv(args.out / "thresholds.csv", index=False, float_format="%.2f")

    # Summary over the 11 held-out events.
    summary = []
    for (method, band), g in per_event_df.groupby(["method", "band"]):
        worst = g.loc[g["iou"].idxmin()]
        chosen = [r for r in per_chip if r["method"] == method and r["band"] == band]
        pooled = summarise(chosen, method, band, "all")
        dry_chips = chips_df[(chips_df.method == method) & (chips_df.band == band)]
        dry_chips = dry_chips[dry_chips["label_m2"] == 0]
        summary.append(
            {
                "method": method,
                "band": band,
                "mean_iou": round(g["iou"].mean(), 4),
                "median_iou": round(g["iou"].median(), 4),
                "worst_iou": round(worst["iou"], 4),
                "worst_event": worst["scope"],
                "best_iou": round(g["iou"].max(), 4),
                "pooled_iou": pooled["iou"],
                "mean_f1": round(g["f1"].mean(), 4),
                "mean_abs_area_error_pct": round(g["area_error_pct"].abs().mean(), 1),
                "false_water_km2_on_52_dry_chips": round(dry_chips["pred_m2"].sum() / 1e6, 2),
            }
        )
    summary_df = pd.DataFrame(summary).sort_values("mean_iou", ascending=False)
    summary_df.to_csv(args.out / "loeo_summary.csv", index=False)

    # Official split, for comparison with published numbers only.
    split_ids = read_split_ids(args.root)
    train_ids = split_ids["train"] + split_ids["valid"]
    official = []
    for variant in ("vv", "vh"):
        t, _ = best_threshold(
            sum(by_id[c][f"{variant}_water"] for c in train_ids),
            sum(by_id[c][f"{variant}_dry"] for c in train_ids),
        )
        for scope in ("test", "bolivia"):
            subset = [by_id[c] for c in split_ids[scope]]
            for method, rule in {
                "otsu_chip": lambda h, v=variant: otsu_from_histogram(h[f"{v}_all"]),
                "tuned": lambda h, t=t: t,
            }.items():
                rows = per_chip_results(subset, method, variant, rule)
                official.append(summarise(rows, method, variant, scope) | {"tuned_db": t})
    pd.DataFrame(official).to_csv(args.out / "official_split.csv", index=False)

    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

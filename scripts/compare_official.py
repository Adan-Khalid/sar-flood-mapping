"""Does the official (random) split flatter a model? Same chips, two ways of training.

For the 90 chips in the official test file, compare:
  official:  the model trained on the official training chips, which include chips of the
             same 10 flood events (one run per seed)
  held out:  the leave-one-event-out models, which never saw any chip of the chip's event
The same comparison is made for the tuned VH threshold, which has no seed. Writes
  reports/comparison/official_seeds.csv        each official U-Net run: seed, IoU on the 90
                                               test chips and on Bolivia, gap to held out
  reports/comparison/official_vs_held_out.csv  mean, lowest and highest over the runs

Usage:
    uv run python -I scripts/compare_official.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sarflood.metrics import scores
from sarflood.sen1floods11 import read_split_ids

OFFICIAL_RUNS = [
    Path("reports/unet/unet_resnet34_official"),
    Path("reports/unet/unet_resnet34_official_seed1"),
    Path("reports/unet/unet_resnet34_official_seed2"),
]


def pooled(rows: pd.DataFrame) -> float:
    return scores(rows["tp"].sum(), rows["fp"].sum(), rows["fn"].sum())["iou"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official-runs", type=Path, nargs="+", default=OFFICIAL_RUNS)
    parser.add_argument("--loeo", type=Path, default=Path("reports/unet/unet_resnet34_loeo"))
    parser.add_argument("--out", type=Path, default=Path("reports/comparison"))
    args = parser.parse_args()
    root = Path("data/raw/sen1floods11")
    test_ids = set(read_split_ids(root)["test"])

    unet_loeo = pd.read_csv(args.loeo / "per_chip.csv")
    unet_loeo = unet_loeo[unet_loeo.chip_id.isin(test_ids)]
    if set(unet_loeo.chip_id) != test_ids:
        raise SystemExit("held-out results do not cover the official test chips")
    held_out = pooled(unet_loeo)

    runs = []
    for run in args.official_runs:
        chips = pd.read_csv(run / "per_chip.csv")
        test = chips[chips.fold == "official_test"]
        if set(test.chip_id) != test_ids or len(test) != len(test_ids):
            raise SystemExit(f"{run}: chip set does not match the official test file")
        info = json.loads((run / "run_info.json").read_text())
        iou = pooled(test)
        runs.append(
            {
                "run": run.name,
                "seed": info["config"]["seed"],
                "iou_official_test": round(iou, 4),
                "iou_official_bolivia": round(pooled(chips[chips.fold == "official_bolivia"]), 4),
                "iou_event_held_out": round(held_out, 4),
                "difference": round(iou - held_out, 4),
            }
        )
    per_seed = pd.DataFrame(runs)
    if per_seed.seed.duplicated().any():
        raise SystemExit("two official runs share a seed")
    per_seed.to_csv(args.out / "official_seeds.csv", index=False)

    base = pd.read_csv("reports/baselines/official_split.csv")
    tuned_official = base[(base.method == "tuned") & (base.band == "vh") & (base.scope == "test")]
    tuned_official = float(tuned_official["iou"].iloc[0])
    chips = pd.read_csv("reports/baselines/per_chip.csv")
    tuned_loeo = chips[(chips.method == "tuned") & (chips.band == "vh")]
    tuned_loeo = pooled(tuned_loeo[tuned_loeo.chip_id.isin(test_ids)])

    official = per_seed["iou_official_test"]
    rows = [
        {
            "method": "unet_resnet34 (VV + VH)",
            "chips": len(test_ids),
            "official_runs": len(per_seed),
            "iou_official_training": round(official.mean(), 4),
            "iou_official_min": official.min(),
            "iou_official_max": official.max(),
            "iou_event_held_out": round(held_out, 4),
        },
        {
            "method": "tuned threshold (VH)",
            "chips": len(test_ids),
            "official_runs": 1,  # no random seed: the same threshold every time
            "iou_official_training": round(tuned_official, 4),
            "iou_official_min": round(tuned_official, 4),
            "iou_official_max": round(tuned_official, 4),
            "iou_event_held_out": round(tuned_loeo, 4),
        },
    ]
    table = pd.DataFrame(rows)
    table["difference"] = (table.iou_official_training - table.iou_event_held_out).round(4)
    table["difference_min"] = (table.iou_official_min - table.iou_event_held_out).round(4)
    table.to_csv(args.out / "official_vs_held_out.csv", index=False)
    print(per_seed.to_string(index=False))
    print()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

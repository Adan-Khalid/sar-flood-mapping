"""Figure: where the U-Net goes wrong (and right) on flood events it never saw.

For each case, the chip is chosen by a fixed rule from the held-out results
(reports/unet/unet_resnet34_loeo/per_chip.csv), the model trained without that event
(models/unet_resnet34_loeo/<event>.pt) predicts it again on this computer, and the recomputed counts
are checked against the counts recorded on Kaggle (written to
reports/unet/unet_resnet34_loeo/failure_cases_check.csv).

Cases:
  Pakistan 2017: chip with the most false water (dry, dark ground called water)
  Somalia 2018:  chip with the most false water
  USA 2019:      chip with the most missed water
  Cambodia 2018: chip with the most correctly found water (for contrast)

Usage:
    uv run python -I scripts/plot_failure_cases.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from sarflood.data import lee_filtered
from sarflood.evaluation import chip_counts
from sarflood.metrics import scores
from sarflood.models import load_trained
from sarflood.sen1floods11 import EVENTS, load_chip
from sarflood.train import predict_probability
from sarflood.viz import WATER_COLOUR, add_scalebar, use_style

CASES = [  # (event, column to maximise, title)
    ("Pakistan", "fp", "False water on dry ground"),
    ("Somalia", "fp", "False water on dry ground"),
    ("USA", "fn", "Missed water"),
    ("Mekong", "tp", "Works well"),
]
TP, FP, FN = "#0072B2", "#D55E00", "#F0E442"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--run", type=Path, default=Path("reports/unet/unet_resnet34_loeo"))
    parser.add_argument("--models", type=Path, default=Path("models/unet_resnet34_loeo"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures/unet_failure_cases.png"))
    args = parser.parse_args()
    use_style()
    torch.set_num_threads(4)

    per_chip = pd.read_csv(args.run / "per_chip.csv")
    stats = pd.read_csv("reports/data/chip_stats.csv").set_index("chip_id")
    event_dates = pd.read_csv("reports/data/chip_counts.csv").set_index("event")
    checks = []
    fig, axes = plt.subplots(len(CASES), 4, figsize=(12, 3.15 * len(CASES)))
    for row, (event, column, title) in enumerate(CASES):
        rows = per_chip[per_chip.event == event]
        cid = rows.loc[rows[column].idxmax(), "chip_id"]
        recorded = rows.set_index("chip_id").loc[cid]
        chip = load_chip(args.root, cid)
        model, norm, config = load_trained(args.models / f"{event}.pt")
        threshold = config["threshold"]
        if config.get("speckle_filter") == "lee":  # the model was trained on filtered chips
            chip = lee_filtered(chip, config["lee_size"], config["lee_enl"])
        with torch.no_grad():
            prob = predict_probability(model, norm.apply(chip), torch.device("cpu"))
        pred = prob > threshold
        counts = chip_counts(pred, chip)
        checks.append(
            {
                "chip_id": cid,
                **{f"{k}_kaggle": int(recorded[k]) for k in ("tp", "fp", "fn")},
                **{f"{k}_here": int(counts[k]) for k in ("tp", "fp", "fn")},
            }
        )
        iou = scores(counts["tp"], counts["fp"], counts["fn"])["iou"]

        lo, hi = np.nanpercentile(chip.vh[chip.valid], [2, 98])
        truth, valid = chip.label == 1, chip.valid
        error = np.full(truth.shape, np.nan)
        error[valid & pred & truth] = 0
        error[valid & pred & ~truth] = 1
        error[valid & ~pred & truth] = 2
        panels = [
            ("Sentinel-1 VH (dB)", None),
            ("Hand label", np.where(truth, 1.0, np.nan)),
            ("U-Net water map", np.where(pred, 1.0, np.nan)),
            ("Agreement", error),
        ]
        for col, (name, overlay) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(chip.vh, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            if col in (1, 2):
                ax.imshow(overlay, cmap=ListedColormap([WATER_COLOUR]), alpha=0.65, vmin=0, vmax=1)
            if col == 3:
                ax.imshow(overlay, cmap=ListedColormap([TP, FP, FN]), vmin=0, vmax=2, alpha=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if row == 0:
                ax.set_title(name, fontsize=10)
        add_scalebar(axes[row, 0], float(stats.loc[cid, "pixel_width_m"]), 1000, "1 km")
        year = str(event_dates.loc[event, "s1_date"])[:4]
        label = f"{EVENTS[event]} {year}: {title}\n{cid}, IoU {iou:.2f}"
        axes[row, 0].set_ylabel(label, fontsize=9, rotation=0, ha="right", va="center", labelpad=8)

    fig.legend(
        handles=[
            Patch(color=TP, label="Water in both"),
            Patch(color=FP, label="U-Net only (false water)"),
            Patch(color=FN, label="Label only (missed water)"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.6, -0.01),
    )
    fig.text(
        0.01,
        -0.03,
        "Chips and labels: Sen1Floods11 (Bonafilia et al. 2020). "
        "Contains modified Copernicus Sentinel data.",
        fontsize=8,
        color="#444444",
    )
    fig.suptitle(
        "U-Net on flood events it never saw: typical failures, and one success",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out)
    check = pd.DataFrame(checks)
    check.to_csv(args.run / "failure_cases_check.csv", index=False)
    print(check.to_string(index=False))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

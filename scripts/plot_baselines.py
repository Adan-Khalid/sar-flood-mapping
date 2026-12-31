"""Figures for the threshold baselines.

  reports/figures/threshold_histograms.png   how water and dry land separate in VH and VV
  reports/figures/baselines_iou_per_event.png  IoU per held-out flood event, per method

Reads only files written by scripts/evaluate_thresholds.py.

Usage:
    uv run python -I scripts/plot_baselines.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sarflood.sen1floods11 import EVENTS
from sarflood.viz import use_style

WATER, DRY = "#0072B2", "#E69F00"
METHODS = [  # (method, band, label, colour, marker)
    ("otsu_chip", "vh", "Otsu on each chip", "#999999", "o"),
    ("otsu_event", "vh", "Otsu on the whole event", "#CC79A7", "s"),
    ("tuned", "vh", "One threshold tuned on the other 10 events", "#0072B2", "D"),
    ("tuned", "vh_lee", "Same, after a 7 x 7 Lee filter", "#009E73", "^"),
]


def histogram_figure(base: Path, out: Path) -> None:
    hist = pd.read_csv(base / "pooled_histograms.csv")
    thresholds = pd.read_csv(base / "thresholds.csv")
    per_chip = pd.read_csv(base / "per_chip.csv")
    centres = (hist["edge_low_db"] + hist["edge_high_db"]) / 2

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 5.6), sharex="col", gridspec_kw={"height_ratios": [1, 3.2]}
    )
    for col, (band, name) in enumerate((("vh", "VH (cross-polarised)"), ("vv", "VV"))):
        top, ax = axes[0, col], axes[1, col]
        water = hist[f"{band}_water"] / hist[f"{band}_water"].sum() / 0.1
        dry = hist[f"{band}_dry"] / hist[f"{band}_dry"].sum() / 0.1
        ax.fill_between(centres, water, color=WATER, alpha=0.35, lw=0)
        ax.plot(centres, water, color=WATER, lw=1.4, label="Water pixels (hand label)")
        ax.fill_between(centres, dry, color=DRY, alpha=0.35, lw=0)
        ax.plot(centres, dry, color=DRY, lw=1.4, label="Dry pixels (hand label)")

        tuned = thresholds[(thresholds.band == band)]["tuned_db"].dropna()
        ax.axvspan(tuned.min() - 0.05, tuned.max() + 0.05, color="black", alpha=0.25, lw=0)
        ax.axvline(tuned.median(), color="black", lw=1.2, ls="--")
        ymax = max(water.max(), dry.max()) * 1.08
        ax.text(
            tuned.median() - 0.4,
            ymax * 0.97,
            f"tuned threshold\n{tuned.min():.1f} to {tuned.max():.1f} dB\n(11 folds)",
            ha="right",
            va="top",
            fontsize=8,
        )
        event_t = thresholds[(thresholds.band == band)]["otsu_event_db"].dropna()
        ax.plot(event_t, np.full(len(event_t), ymax * 0.02), "|", color="#CC79A7", ms=14, mew=1.6)
        ax.text(event_t.max() + 0.3, ymax * 0.05, "Otsu per event", color="#CC79A7", fontsize=8)
        ax.set_ylim(0, ymax)
        ax.set_xlim(-35, 0)
        ax.set_xlabel(f"Sentinel-1 {name} backscatter (dB)")
        ax.set_ylabel("Share of pixels per dB")
        if col == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.83))

        chip_t = per_chip[(per_chip.method == "otsu_chip") & (per_chip.band == band)][
            "threshold_db"
        ]
        top.hist(chip_t.dropna(), bins=np.arange(-35, 0.01, 0.5), color="#999999")
        top.set_ylabel("Chips")
        top.set_title(f"{name}: Otsu threshold of each of the 446 chips", loc="left", fontsize=10)

    fig.suptitle(
        "Water and dry land overlap in radar backscatter: where the classic thresholds sit",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.01,
        -0.02,
        "All 446 hand-labelled Sen1Floods11 chips. Each curve is scaled to its own total "
        "(dry pixels outnumber water about 8 to 1). Pixels darker than the threshold are "
        "called water. Contains modified Copernicus Sentinel data.",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def per_event_figure(base: Path, out: Path) -> None:
    per_event = pd.read_csv(base / "loeo_per_event.csv")
    counts = pd.read_csv("reports/data/chip_counts.csv").set_index("event")
    ref = per_event[(per_event.method == "tuned") & (per_event.band == "vh")].set_index("scope")
    order = ref["iou"].sort_values().index.tolist()  # worst at the bottom
    labels = [
        f"{EVENTS[e]} {counts.loc[e, 's1_date'][:4]} ({int(counts.loc[e, 'chips'])} chips)"
        for e in order
    ]

    fig, ax = plt.subplots(figsize=(9, 6.4))
    y = np.arange(len(order))
    for i, (method, band, label, colour, marker) in enumerate(METHODS):
        sel = per_event[(per_event.method == method) & (per_event.band == band)]
        sel = sel.set_index("scope").loc[order]
        offset = (i - 1.5) * 0.13
        ax.scatter(sel["iou"], y + offset, color=colour, marker=marker, s=38, label=label, zorder=3)
        ax.plot(
            [sel["iou"].mean()] * 2,
            [-0.8, len(order) - 0.4],
            color=colour,
            lw=1.0,
            ls=":",
            zorder=2,
        )
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.8, len(order) - 0.4)
    ax.set_xlabel("Water IoU on the held-out event (pooled over its chips); dotted line = mean")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)
    ax.set_title(
        "Classic thresholds on VH, each flood event kept out in turn",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.01,
        -0.01,
        "Sen1Floods11 hand-labelled chips, leave one event out. Arid events (Somalia, "
        "Pakistan 2017) are hardest for every threshold.",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, default=Path("reports/baselines"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    use_style()
    args.figures.mkdir(parents=True, exist_ok=True)
    histogram_figure(args.base, args.figures / "threshold_histograms.png")
    per_event_figure(args.base, args.figures / "baselines_iou_per_event.png")
    print("Saved threshold_histograms.png and baselines_iou_per_event.png")


if __name__ == "__main__":
    main()

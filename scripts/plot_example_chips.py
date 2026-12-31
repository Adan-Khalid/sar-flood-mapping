"""Figure: one hand-labelled radar chip from each of the 11 flood events.

Chip choice is fixed by a rule, not picked by eye: among the event's chips with at least 95 %
valid pixels, the one whose water share is closest to 30 %. The radar backdrop is VH in dB with
one grey stretch for all panels (2nd to 98th percentile of the shown chips), so the panels can
be compared with each other.

Usage:
    uv run python -I scripts/plot_example_chips.py
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from sarflood.sen1floods11 import EVENTS, load_chip
from sarflood.viz import UNLABELLED_COLOUR, WATER_COLOUR, add_north_arrow, add_scalebar, use_style

TARGET_WATER = 0.30
MIN_VALID = 0.95


def pick_chip(stats: pd.DataFrame, event: str) -> str:
    rows = stats[stats["event"] == event]
    good = rows[rows["valid_fraction"] >= MIN_VALID]
    pool = good if len(good) else rows.nlargest(1, "valid_fraction")
    return pool.iloc[(pool["water_fraction"] - TARGET_WATER).abs().argsort()].iloc[0]["chip_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--reports", type=Path, default=Path("reports/data"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/figures/sen1floods11_example_chips.png")
    )
    args = parser.parse_args()

    use_style()
    stats = pd.read_csv(args.reports / "chip_stats.csv")
    counts = pd.read_csv(args.reports / "chip_counts.csv").set_index("event")

    events = sorted(EVENTS, key=lambda e: EVENTS[e])
    chosen = {e: pick_chip(stats, e) for e in events}
    chips = {e: load_chip(args.root, cid) for e, cid in chosen.items()}

    pooled = np.concatenate([c.vh[c.valid] for c in chips.values()])
    lo, hi = np.percentile(pooled, [2, 98])

    fig, axes = plt.subplots(3, 4, figsize=(12, 9.6))
    overlay = ListedColormap([UNLABELLED_COLOUR, WATER_COLOUR])
    for ax, event in zip(axes.flat, events, strict=False):
        chip = chips[event]
        ax.imshow(chip.vh, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        layer = np.full(chip.label.shape, np.nan)
        layer[chip.label == -1] = 0
        layer[chip.label == 1] = 1
        ax.imshow(layer, cmap=overlay, vmin=0, vmax=1, alpha=0.6, interpolation="nearest")
        row = stats.set_index("chip_id").loc[chosen[event]]
        day = date.fromisoformat(counts.loc[event, "s1_date"])
        when = f"{day.day} {day:%b %Y}"  # portable: no %-d on Windows
        n_chips = int(counts.loc[event, "chips"])
        ax.set_title(f"{EVENTS[event]}\n{when}, {n_chips} chips", fontsize=10, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        add_scalebar(ax, pixel_size_m=float(row["pixel_width_m"]), length_m=1000, label="1 km")
        tag = f"{chosen[event]}\nwater {row['water_fraction']:.0%}"
        box = {"fc": "white", "ec": "none", "alpha": 0.75, "pad": 1.5}
        ax.text(
            0.98, 0.02, tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, bbox=box
        )

    key = axes.flat[-1]
    key.axis("off")
    add_north_arrow(key, 0.12, 0.92)
    key.legend(
        handles=[
            Patch(fc=WATER_COLOUR, alpha=0.6, label="Water (hand label)"),
            Patch(fc=UNLABELLED_COLOUR, alpha=0.6, label="Not labelled"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.25, 0.98),
        fontsize=9,
    )
    note = (
        "Sentinel-1 VH backscatter, grey scale\n"
        f"from {lo:.1f} dB (black) to {hi:.1f} dB (white).\n\n"
        "Each chip: 512 x 512 pixels, about\n10 m, north up.\n\n"
        "Data: Sen1Floods11 (Bonafilia et al.,\n2020), hand-labelled set.\n"
        "Contains modified Copernicus\nSentinel data."
    )
    key.text(0.0, 0.62, note, transform=key.transAxes, va="top", fontsize=8.5)

    title = "Training data: one hand-labelled radar chip from each of the 11 flood events"
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    pd.DataFrame({"event": list(chosen), "chip_id": list(chosen.values())}).to_csv(
        args.reports / "example_chips.csv", index=False
    )
    print(f"Saved {args.out} (VH stretch {lo:.2f} to {hi:.2f} dB)")


if __name__ == "__main__":
    main()

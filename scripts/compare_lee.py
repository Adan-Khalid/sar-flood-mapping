"""Does a Lee speckle filter help? The same question asked of the threshold and of the U-Net.

Both halves use the 11 held-out flood events, the same folds and the same scoring:
  threshold: the VH threshold tuned on the other 10 events, on raw and on Lee-filtered VH
             (reports/baselines/, written by scripts/evaluate_thresholds.py)
  U-Net:     configs/unet_resnet34.yaml and configs/unet_resnet34_lee.yaml, where the only
             change is a 7 x 7 Lee filter (ENL 4.4) on every chip before normalisation
             (reports/unet/unet_resnet34_loeo and reports/unet/unet_resnet34_lee_loeo)

Writes:
  reports/comparison/lee_effect_by_event.csv  IoU per event without and with the filter
  reports/comparison/lee_effect.csv           mean change with a bootstrap 95 % interval over
                                              events, events better and worse, pooled IoU,
                                              precision, recall and area error
  reports/figures/lee_effect.png

Usage:
    uv run python -I scripts/compare_lee.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sarflood.evaluation import bootstrap_mean_ci
from sarflood.sen1floods11 import EVENTS
from sarflood.viz import use_style

# (key, label, colour) in the colours used for the same methods in loeo_iou_per_event.png
FAMILIES = [
    ("threshold", "Threshold tuned on the other 10 events (VH)", "#009E73"),
    ("unet", "U-Net, ResNet-34 encoder (VV + VH)", "#D55E00"),
]


def pooled_iou(per_chip: pd.DataFrame) -> float:
    tp, fp, fn = per_chip["tp"].sum(), per_chip["fp"].sum(), per_chip["fn"].sum()
    return float(tp / (tp + fp + fn))


def load(args: argparse.Namespace) -> dict[str, dict[str, tuple[pd.DataFrame, pd.DataFrame]]]:
    """For each family: {"without": (per_event, per_chip), "with": (per_event, per_chip)}."""
    events = sorted(EVENTS)
    base_events = pd.read_csv(args.baselines / "loeo_per_event.csv")
    base_chips = pd.read_csv(args.baselines / "per_chip.csv")

    def baseline(band: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        sel = base_events[(base_events.method == "tuned") & (base_events.band == band)]
        chips = base_chips[(base_chips.method == "tuned") & (base_chips.band == band)]
        return sel.set_index("scope").loc[events], chips

    def run(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        per_event = pd.read_csv(folder / "per_event.csv").set_index("scope")
        missing = sorted(set(events) - set(per_event.index))
        if missing:
            raise SystemExit(f"{folder}: no result for {missing}")
        return per_event.loc[events], pd.read_csv(folder / "per_chip.csv")

    data = {
        "threshold": {"without": baseline("vh"), "with": baseline("vh_lee")},
        "unet": {"without": run(args.plain), "with": run(args.lee)},
    }
    for family, parts in data.items():  # both sides must be scored on the same chips
        a, b = (set(parts[k][1]["chip_id"]) for k in ("without", "with"))
        if a != b:
            raise SystemExit(f"{family}: the two runs were scored on different chips")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baselines", type=Path, default=Path("reports/baselines"))
    parser.add_argument("--plain", type=Path, default=Path("reports/unet/unet_resnet34_loeo"))
    parser.add_argument("--lee", type=Path, default=Path("reports/unet/unet_resnet34_lee_loeo"))
    parser.add_argument("--out", type=Path, default=Path("reports/comparison"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/lee_effect.png"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = load(args)
    events = sorted(EVENTS)
    by_event = pd.DataFrame(index=pd.Index(events, name="event"))
    summary = []
    for family, label, _ in FAMILIES:
        without, with_lee = data[family]["without"], data[family]["with"]
        change = with_lee[0]["iou"].to_numpy() - without[0]["iou"].to_numpy()
        by_event[f"{family}_iou"] = without[0]["iou"]
        by_event[f"{family}_lee_iou"] = with_lee[0]["iou"]
        by_event[f"{family}_change"] = change
        lo, hi = bootstrap_mean_ci(change)
        row = {
            "method": family,
            "label": label,
            "events": len(change),
            "mean_iou": round(without[0]["iou"].mean(), 4),
            "mean_iou_lee": round(with_lee[0]["iou"].mean(), 4),
            "mean_change": round(float(change.mean()), 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            "events_better": int((change > 0).sum()),
            "events_worse": int((change < 0).sum()),
            "pooled_iou": round(pooled_iou(without[1]), 4),
            "pooled_iou_lee": round(pooled_iou(with_lee[1]), 4),
        }
        for col in ("precision", "recall"):
            row[f"mean_{col}"] = round(without[0][col].mean(), 4)
            row[f"mean_{col}_lee"] = round(with_lee[0][col].mean(), 4)
        row["mean_abs_area_error_pct"] = round(without[0]["area_error_pct"].abs().mean(), 1)
        row["mean_abs_area_error_pct_lee"] = round(with_lee[0]["area_error_pct"].abs().mean(), 1)
        summary.append(row)
    by_event.round(4).to_csv(args.out / "lee_effect_by_event.csv")
    table = pd.DataFrame(summary)
    table.to_csv(args.out / "lee_effect.csv", index=False)

    # Figure: change in IoU per event, one panel per method, rows shared.
    use_style()
    counts = pd.read_csv("reports/data/chip_counts.csv").set_index("event")
    order = by_event["unet_change"].sort_values().index.tolist()
    labels = [f"{EVENTS[e]} {str(counts.loc[e, 's1_date'])[:4]}" for e in order]
    y = np.arange(len(order))
    span = float(np.abs(by_event[[f"{f}_change" for f, _, _ in FAMILIES]].to_numpy()).max())
    limit = np.ceil(span * 1.15 / 0.05) * 0.05
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    for ax, (family, label, colour), row in zip(axes, FAMILIES, summary, strict=True):
        values = by_event.loc[order, f"{family}_change"].to_numpy()
        ax.axvspan(row["ci95_low"], row["ci95_high"], color=colour, alpha=0.12, lw=0, zorder=1)
        ax.axvline(row["mean_change"], color=colour, lw=1.0, ls=":", zorder=2)
        ax.axvline(0, color="#555555", lw=0.9, zorder=2)
        ax.hlines(y, 0, values, color=colour, lw=2, zorder=3)
        ax.scatter(values, y, color=colour, s=42, zorder=4, edgecolors="white", linewidths=1.5)
        ax.set_xlim(-limit, limit)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xlabel("IoU with the Lee filter minus IoU without")
        note = (
            f"Mean {row['mean_change']:+.3f}, 95 % interval\n"
            f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]; "
            f"better on {row['events_better']} of {row['events']} events"
        )
        ax.text(0.02, 0.98, note, transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                bbox={"fc": "white", "ec": "none", "alpha": 0.9, "pad": 2})  # fmt: skip
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    axes[0].set_ylim(-0.7, len(order) + 0.9)  # headroom so the notes sit above the top row
    fig.suptitle(
        "What a 7 x 7 Lee speckle filter changes on each held-out flood event",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.01,
        -0.01,
        "Each event is scored by a model or threshold that never saw it. Shaded band: bootstrap "
        "95 % interval of the mean change over events; dotted line: mean.",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure)
    print(table.T.to_string(header=False))
    print()
    print(by_event.round(4).to_string())
    print(f"Saved {args.figure}")


if __name__ == "__main__":
    main()

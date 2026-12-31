"""Compare every method on the 11 held-out flood events: thresholds and networks side by side.

Reads the per-event and per-chip files written by scripts/evaluate_thresholds.py and by
scripts/train_unet.py (one or more --runs), and writes:
  reports/comparison/loeo_iou_by_event.csv   one row per event, one column per method
  reports/comparison/loeo_summary.csv        mean, median, worst, pooled IoU, area error
  reports/comparison/paired_vs_reference.csv each method against the reference baseline:
                                             events won, mean IoU difference and a bootstrap
                                             95 % interval over events
  reports/comparison/paired_networks.csv     the same for every pair of networks given: the
                                             earlier run in --runs minus the later one
  reports/figures/loeo_iou_per_event.png     events sorted by the last run given

Usage (one line):
    uv run python -I scripts/compare_methods.py --runs
        reports/terramind/terramind_v1_base_loeo reports/unet/unet_resnet34_loeo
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

BASELINES = [  # (method, band, label, colour, marker)
    ("otsu_event", "vh", "Otsu on the whole event (VH)", "#CC79A7", "s"),
    ("tuned", "vh", "Threshold tuned on the other 10 events (VH)", "#56B4E9", "D"),
    ("tuned", "vh_lee", "Same, after a 7 x 7 Lee filter", "#009E73", "^"),
]
NETWORK_STYLE = {  # Okabe-Ito colours, checked with the palette validator (5 methods)
    "unet_resnet34": ("U-Net, ResNet-34 encoder (VV + VH)", "#D55E00", "o"),
    "terramind_v1_base": ("TerraMind 1.0 base, fine-tuned (VV + VH)", "#0072B2", "P"),
}
REFERENCE = "tuned/vh_lee"


def method_key(method: str, band: str) -> str:
    return f"{method}/{band}"


def pooled_iou(per_chip: pd.DataFrame) -> float:
    tp, fp, fn = per_chip["tp"].sum(), per_chip["fp"].sum(), per_chip["fn"].sum()
    return float(tp / (tp + fp + fn))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="*", default=[], help="network run folders")
    parser.add_argument("--baselines", type=Path, default=Path("reports/baselines"))
    parser.add_argument("--out", type=Path, default=Path("reports/comparison"))
    parser.add_argument(
        "--figure", type=Path, default=Path("reports/figures/loeo_iou_per_event.png")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base_events = pd.read_csv(args.baselines / "loeo_per_event.csv")
    base_chips = pd.read_csv(args.baselines / "per_chip.csv")
    events = sorted(EVENTS)

    tables, chips, styles = {}, {}, {}
    for method, band, label, colour, marker in BASELINES:
        key = method_key(method, band)
        sel = base_events[(base_events.method == method) & (base_events.band == band)]
        tables[key] = sel.set_index("scope").loc[events]
        chips[key] = base_chips[(base_chips.method == method) & (base_chips.band == band)]
        styles[key] = (label, colour, marker)
    for run in args.runs:
        per_event = pd.read_csv(run / "per_event.csv").set_index("scope")
        missing = sorted(set(events) - set(per_event.index))
        if missing:
            raise SystemExit(f"{run}: no result for {missing}; run all 11 folds first")
        name = per_event["method"].iloc[0]
        key = method_key(name, per_event["band"].iloc[0])
        tables[key] = per_event.loc[events]
        chips[key] = pd.read_csv(run / "per_chip.csv")
        styles[key] = NETWORK_STYLE.get(name, (name, "#000000", "o"))

    iou = pd.DataFrame({k: t["iou"] for k, t in tables.items()})
    iou.index.name = "event"
    iou.round(4).to_csv(args.out / "loeo_iou_by_event.csv")

    summary = []
    for key, table in tables.items():
        worst = table["iou"].idxmin()
        summary.append(
            {
                "method": key,
                "label": styles[key][0],
                "mean_iou": round(table["iou"].mean(), 4),
                "median_iou": round(table["iou"].median(), 4),
                "worst_iou": round(table["iou"].min(), 4),
                "worst_event": worst,
                "best_iou": round(table["iou"].max(), 4),
                "pooled_iou": round(pooled_iou(chips[key]), 4),
                "mean_f1": round(table["f1"].mean(), 4),
                "mean_abs_area_error_pct": round(table["area_error_pct"].abs().mean(), 1),
            }
        )
    pd.DataFrame(summary).sort_values("mean_iou", ascending=False).to_csv(
        args.out / "loeo_summary.csv", index=False
    )

    paired = []
    ref = iou[REFERENCE].to_numpy()
    for key in iou.columns:
        if key == REFERENCE:
            continue
        diff = iou[key].to_numpy() - ref
        lo, hi = bootstrap_mean_ci(diff)
        paired.append(
            {
                "method": key,
                "reference": REFERENCE,
                "events_better": int((diff > 0).sum()),
                "events_worse": int((diff < 0).sum()),
                "mean_iou_difference": round(float(diff.mean()), 4),
                "ci95_low": round(lo, 4),
                "ci95_high": round(hi, 4),
            }
        )
    pd.DataFrame(paired).to_csv(args.out / "paired_vs_reference.csv", index=False)

    networks = [k for k in iou.columns if k not in {method_key(m, b) for m, b, *_ in BASELINES}]
    pairs = []
    for i, key in enumerate(networks):
        for other in networks[i + 1 :]:
            diff = iou[key].to_numpy() - iou[other].to_numpy()
            lo, hi = bootstrap_mean_ci(diff)
            pairs.append(
                {
                    "method": key,
                    "reference": other,
                    "events_better": int((diff > 0).sum()),
                    "events_worse": int((diff < 0).sum()),
                    "mean_iou_difference": round(float(diff.mean()), 4),
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                    "pooled_iou_difference": round(
                        pooled_iou(chips[key]) - pooled_iou(chips[other]), 4
                    ),
                }
            )
    if pairs:
        pd.DataFrame(pairs).to_csv(args.out / "paired_networks.csv", index=False)

    # Figure: one row per event, one marker per method; sorted by the last method given.
    use_style()
    counts = pd.read_csv("reports/data/chip_counts.csv").set_index("event")
    order = iou[iou.columns[-1]].sort_values().index.tolist()
    labels = [
        f"{EVENTS[e]} {counts.loc[e, 's1_date'][:4]} ({int(counts.loc[e, 'chips'])} chips)"
        for e in order
    ]
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    y = np.arange(len(order))
    n = len(iou.columns)
    for i, key in enumerate(iou.columns):
        label, colour, marker = styles[key]
        offset = (i - (n - 1) / 2) * 0.14
        ax.scatter(iou.loc[order, key], y + offset, color=colour, marker=marker, s=40,
                   label=label, zorder=3)  # fmt: skip
        mean = iou[key].mean()
        ax.plot([mean, mean], [-0.8, len(order) - 0.4], color=colour, lw=1.0, ls=":", zorder=2)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.8, len(order) - 0.4)
    ax.set_xlabel("Water IoU on the held-out event (pooled over its chips); dotted line = mean")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)
    title = "Each flood event kept out of training in turn"
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    note = (
        "Sen1Floods11 hand-labelled chips, Sentinel-1 only. Every method scored by the same "
        "code (sarflood/evaluation.py)."
    )
    fig.text(0.01, -0.01, note, fontsize=8, color="#444444")
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure)
    print(pd.DataFrame(summary).sort_values("mean_iou", ascending=False).to_string(index=False))
    print()
    print(pd.DataFrame(paired).to_string(index=False))
    if pairs:
        print()
        print(pd.DataFrame(pairs).to_string(index=False))


if __name__ == "__main__":
    main()

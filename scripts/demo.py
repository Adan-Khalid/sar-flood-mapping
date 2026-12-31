"""Map water on a small piece of the Sindh scene and check it. No download needed.

The sample in data/sample/ is a 10 km x 10 km block of the Sentinel-1 image of 11 Sep 2022
(how it was picked: scripts/make_sample.py). This script runs the radar baseline from scratch,
a 7 x 7 Lee filter and the VH threshold tuned on the 11 training floods, then puts the network
maps from the full run next to it and scores all three against the expert outlines.

One block is an example, not the result: the result is the score of the whole study area
(reports/sindh/scores.csv).

Outputs: reports/demo/sindh_sample.png and sindh_sample_scores.csv

Usage:
    uv run python scripts/demo.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from sarflood.metrics import confusion, scores
from sarflood.speckle import db_to_linear, lee_filter, linear_to_db
from sarflood.viz import use_style

STEM = "sindh_2022-09-11"
NAMES = {
    "vh_tuned_lee": "Radar threshold (Lee filter)",
    "unet_final": "U-Net",
    "terramind_final": "TerraMind",
}
CLASSES = {  # code: colour, label
    0: ("#E9E9E9", "dry in both"),
    1: ("#0072B2", "water in both"),
    2: ("#D55E00", "mapped as water, outlines dry"),
    3: ("#F0E442", "missed water"),
}


def read(path: Path) -> tuple[np.ndarray, tuple[str, ...]]:
    with rasterio.open(path) as src:
        return src.read(), src.descriptions


def lee_threshold_map(vh_db: np.ndarray, settings: dict) -> np.ndarray:
    """Water where the Lee-filtered VH backscatter is below the tuned threshold."""
    lee = settings["lee_filter"]
    filtered = linear_to_db(lee_filter(db_to_linear(vh_db), lee["size"], lee["enl"]))
    return filtered < settings["thresholds_db"]["vh_lee"]["db"]


def run(sample: Path, frozen: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """Scores, water maps and the VH image of the sample."""
    radar, _ = read(sample / f"{STEM}_radar.tif")
    stored, methods = read(sample / f"{STEM}_maps.tif")
    outlines = read(sample / f"{STEM}_outlines.tif")[0][0]
    vh = np.where(radar[1] == -32768, np.nan, radar[1] / 100.0)
    settings = json.loads(frozen.read_text(encoding="utf-8"))
    maps = {m: stored[i] == 1 for i, m in enumerate(methods)}
    fresh = lee_threshold_map(vh, settings)
    same = float((fresh == maps["vh_tuned_lee"]).mean())
    maps["vh_tuned_lee"] = fresh
    truth, valid = outlines > 0, np.isfinite(vh)
    rows = []
    for method, name in NAMES.items():
        s = scores(**confusion(maps[method], truth, valid))
        rows.append({"method": name, **{k: round(s[k], 4) for k in ("iou", "precision", "recall")}})
    table = pd.DataFrame(rows)
    table["same_as_full_run"] = [round(same, 6), 1.0, 1.0]
    return table, {m: np.where(truth, np.where(w, 1, 3), np.where(w, 2, 0)) for m, w in
                   maps.items()}, vh  # fmt: skip


def figure(table: pd.DataFrame, maps: dict[str, np.ndarray], vh: np.ndarray, out: Path) -> None:
    use_style()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.1, wspace=0.03)
    axes[0].imshow(vh, cmap="gray", vmin=-32, vmax=-10, interpolation="antialiased")
    axes[0].set_title("Radar image (VH), 10 km across", loc="left", fontsize=11)
    cmap = ListedColormap([c for c, _ in CLASSES.values()])
    for ax, (method, name), iou in zip(axes[1:], NAMES.items(), table.iou, strict=True):
        ax.imshow(maps[method], cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
        ax.set_title(f"{name}: IoU {iou:.2f}", loc="left", fontsize=11)
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=[Patch(fc=c, ec="#999999", label=n) for c, n in CLASSES.values()],
               loc="lower left", bbox_to_anchor=(0.0, -0.01), ncol=4, fontsize=10)  # fmt: skip
    fig.text(0.995, 0.03, "Contains modified Copernicus Sentinel data 2022. Outlines: Kuro Siwo.",
             ha="right", fontsize=8.5, color="#444444")  # fmt: skip
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=Path, default=Path("data/sample"))
    parser.add_argument("--settings", type=Path, default=Path("reports/sindh/frozen_settings.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/demo"))
    args = parser.parse_args()
    table, maps, vh = run(args.sample, args.settings)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "sindh_sample_scores.csv", index=False)
    figure(table, maps, vh, args.out / "sindh_sample.png")
    print(table.to_string(index=False))
    print(f"Saved {(args.out / 'sindh_sample.png').as_posix()}")


if __name__ == "__main__":
    main()

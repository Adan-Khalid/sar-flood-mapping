"""Check the Sindh water maps for seams along the borders of the inference tiles.

Each tile's core (1,024 pixels) is predicted from a window with a 64-pixel margin on every side
(sarflood.scene.tiles). If a model's output depends on what else is in that window, two
neighbouring cores can disagree where they meet, and the map shows straight edges.

For every method this counts, across every vertical and horizontal core border, the share of
neighbouring pixel pairs (one on each side) where one pixel is water and the other is dry. As a
control, the same share is counted across lines halfway between borders, where there is no
border but the same kind of ground. A ratio near 1 means no seam. The thresholds work pixel by
pixel (the Lee filter looks 3 pixels away, well inside the margin), so they show what "no seam"
looks like on these images.

Output: reports/sindh/tile_seams.csv

Usage:
    uv run python -I scripts/check_tile_seams.py --dates 2022-05-26 2022-08-30 2022-09-11
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from sarflood.scene import tiles
from sarflood.sindh import MAP_SETS, available_sets, water_band

NODATA = 255
TILE, MARGIN = 1024, 64  # as in scripts/map_sindh.py


def line_counts(src, band: int, lines: list[int], axis: str) -> tuple[int, int]:
    """Pixel pairs across each line (between index line-1 and line) and how many disagree."""
    pairs = disagree = 0
    for pos in lines:
        if axis == "col":
            a = src.read(band, window=Window(pos - 1, 0, 2, src.height))
            left, right = a[:, 0], a[:, 1]
        else:
            a = src.read(band, window=Window(0, pos - 1, src.width, 2))
            left, right = a[0], a[1]
        ok = (left != NODATA) & (right != NODATA)
        pairs += int(ok.sum())
        disagree += int((ok & (left != right)).sum())
    return pairs, disagree


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    args = parser.parse_args()

    sets = available_sets(args.maps, args.dates, args.reports)
    rows = []
    for date in args.dates:
        first = water_band(args.maps, date, MAP_SETS[sets[0]]["methods"][0])[0]
        with rasterio.open(first) as src:
            height, width = src.height, src.width
        cores = tiles(height, width, TILE, MARGIN)
        borders = {
            "col": sorted({int(t.core.col_off) for t in cores} - {0}),
            "row": sorted({int(t.core.row_off) for t in cores} - {0}),
        }
        limit = {"col": width, "row": height}
        controls = {k: [b - TILE // 2 for b in v] for k, v in borders.items()}
        for k in controls:  # the half-way line after the last border, if it fits
            last = borders[k][-1] + TILE // 2
            if last < limit[k]:
                controls[k].append(last)
        for name in sets:
            for method in MAP_SETS[name]["methods"]:
                path, band = water_band(args.maps, date, method)
                with rasterio.open(path) as src:
                    for kind, lines in (("tile border", borders), ("mid-tile control", controls)):
                        p = d = 0
                        for axis in ("col", "row"):
                            pa, di = line_counts(src, band, lines[axis], axis)
                            p, d = p + pa, d + di
                        rows.append({"date": date, "method": method, "line": kind,
                                     "pixel_pairs": p, "disagree": d,
                                     "disagree_share": d / p if p else np.nan})  # fmt: skip
        print(f"{date}: done", flush=True)
    table = pd.DataFrame(rows)
    wide = table.pivot_table(index=["date", "method"], columns="line", values="disagree_share")
    wide["ratio"] = wide["tile border"] / wide["mid-tile control"]
    out = table.merge(wide["ratio"].reset_index(), on=["date", "method"])
    out.round(5).to_csv(args.reports / "tile_seams.csv", index=False)
    print(wide.round(4).to_string())


if __name__ == "__main__":
    main()

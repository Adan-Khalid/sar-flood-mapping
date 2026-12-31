"""Pictures for the front page, all drawn from the real Sindh radar images and water maps.

  assets/hero.png            26 May and 30 Aug 2022 side by side: radar image, mapped water on top
  assets/demo.gif            the three dates one after the other, then the check against the
                             expert outlines
  assets/social-preview.png  1280 x 640 card for the repository page

Background: VH backscatter, averaged in linear power over 8 x 8 pixels (80 m), then shown in dB
with a sand-coloured scale. Blue: share of each 80 m block that TerraMind maps as water. Numbers
printed on the pictures are read from reports/sindh/water_km2.csv and scores.csv.

Usage:
    uv run python -I scripts/make_visuals.py
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image

from sarflood.sindh import study_area, water_band

STEP = 8  # 80 m blocks
METHOD = "terramind_final"
BASELINE = "vh_tuned_lee"
DATES = {
    "2022-05-26": "26 May 2022",
    "2022-08-30": "30 August 2022",
    "2022-09-11": "11 September 2022",
}
BEFORE, FLOOD, TEST = DATES
NODATA = 255
SAND = LinearSegmentedColormap.from_list(
    "sand", ["#15110d", "#4a3a29", "#9a7d57", "#d8bf94", "#fbf3df"]
)
WATER, FALSE_WATER, MISSED, INK = "#1f8fe0", "#e4572e", "#ffe600", "#15110d"
WIDE = (67.33, 68.55, 27.05, 27.61)  # west, east, south, north: flood plain, Larkana, the Indus
TOWNS = {
    "Larkana": (68.21015, 27.55648),
    "Khairpur Nathan Shah": (67.73479, 27.09084),
    "Dadu": (67.7805, 26.72748),
}
CREDIT = "Contains modified Copernicus Sentinel data 2022."
GIF_CREDIT = "Modified Copernicus Sentinel data 2022. Outlines: Kuro Siwo. Towns © OpenStreetMap."
FONT = {"font.family": ["Segoe UI", "DejaVu Sans"], "savefig.bbox": None, "savefig.pad_inches": 0}


def overviews(radar: Path, maps: Path, cache: Path) -> dict[str, np.ndarray]:
    """80 m block averages of every layer, kept in a cache file because reading takes minutes."""
    if cache.is_file():
        with np.load(cache) as z:
            return dict(z)
    out = {}
    with rasterio.open(maps / "kurosiwo_labels.tif") as src:
        h, w = src.height // STEP, src.width // STEP
        labels = src.read(1)[: h * STEP, : w * STEP]
        out["grid"] = np.array([src.transform.c, src.transform.f, src.transform.a * STEP])

    def blocks(a: np.ndarray) -> np.ndarray:
        return a.reshape(-1, STEP, w, STEP)

    for date in DATES:
        with rasterio.open(radar / f"{date}_sigma0_db.tif") as src:
            band = src.descriptions.index("Sigma0_VH_db") + 1
            vh = np.full((h, w), np.nan, "float32")
            for r in range(0, h, 128):
                n = min(128, h - r)
                db = src.read(band, window=((r * STEP, (r + n) * STEP), (0, w * STEP)))
                good = blocks(db != src.nodata)
                power = blocks(np.where(db != src.nodata, 10.0 ** (db / 10.0), 0.0))
                total, count = power.sum(axis=(1, 3)), good.sum(axis=(1, 3))
                with np.errstate(divide="ignore", invalid="ignore"):
                    vh[r : r + n] = 10 * np.log10(total / count)
        out[f"{date}_vh"] = vh
        path, band = water_band(maps, date, METHOD)
        with rasterio.open(path) as src:
            water = src.read(band)[: h * STEP, : w * STEP]
        out[f"{date}_water"] = blocks(water == 1).mean(axis=(1, 3)).astype("float32")
        if date == TEST:
            scored = (labels != NODATA) & (water != NODATA)
            for name, mask in (
                ("agree", (labels > 0) & (water == 1)),
                ("false", (labels == 0) & (water == 1)),
                ("missed", (labels > 0) & (water == 0)),
            ):
                out[name] = blocks(mask & scored).mean(axis=(1, 3)).astype("float32")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


class Scene:
    """The overview layers cut to a longitude and latitude box."""

    def __init__(self, layers: dict[str, np.ndarray], box: tuple | None = None):
        left, top, px = layers["grid"]
        h, w = layers["agree"].shape
        west, east, south, north = box or (left, left + w * px, top - h * px, top)
        self.rows = slice(max(round((top - north) / px), 0), min(round((top - south) / px), h))
        self.cols = slice(max(round((west - left) / px), 0), min(round((east - left) / px), w))
        self.layers, self.px = layers, px
        self.extent = (left + self.cols.start * px, left + self.cols.stop * px,
                       top - self.rows.stop * px, top - self.rows.start * px)  # fmt: skip

    def cut(self, name: str) -> np.ndarray:
        return self.layers[name][self.rows, self.cols]

    def radar(self, date: str) -> np.ndarray:
        vh = np.nan_to_num(self.cut(f"{date}_vh"), nan=-40.0, neginf=-40.0)
        return SAND(np.clip((vh + 27) / 15, 0, 1) ** 0.9)[..., :3]

    def paint(self, base: np.ndarray, date: str, layer: str, colour: str) -> np.ndarray:
        """Blend a colour in by the share of water; radar brightness still shows through."""
        share = 0.92 * np.nan_to_num(self.cut(layer))[..., None]
        vh = np.nan_to_num(self.cut(f"{date}_vh"), nan=-34.0, neginf=-34.0)
        light = 0.75 + 0.5 * np.clip((vh + 34) / 16, 0, 1)[..., None]
        return base * (1 - share) + np.clip(np.array(to_rgb(colour)) * light, 0, 1) * share

    def flood(self, date: str) -> np.ndarray:
        return self.paint(self.radar(date), date, f"{date}_water", WATER)

    def check(self) -> np.ndarray:
        image = self.paint(self.radar(TEST), TEST, "agree", WATER)
        image = self.paint(image, TEST, "false", FALSE_WATER)
        return self.paint(image, TEST, "missed", MISSED)


def save_small(fig, out: Path) -> None:
    """Save with a 256-colour palette: a third of the size, and GitHub's preview limit is 1 MB."""
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=100)
    plt.close(fig)
    image = Image.open(buffer).convert("RGB")
    image.quantize(256, method=Image.Quantize.MEDIANCUT).save(out, optimize=True)


def halo(width: float = 2.5, colour: str = INK) -> list:
    return [pe.withStroke(linewidth=width, foreground=colour)]


def draw(ax, scene: Scene, image: np.ndarray, outline: np.ndarray, size: float, towns=TOWNS):
    west, east, south, north = scene.extent
    ax.imshow(np.clip(image, 0, 1), extent=scene.extent, interpolation="antialiased")
    ax.plot(outline[:, 0], outline[:, 1], color="white", lw=0.9, alpha=0.75)
    for name, (lon, lat) in towns.items():
        if west < lon < east and south < lat < north - 0.01:
            ax.plot(lon, lat, "o", ms=size * 0.42, color="white", mec=INK, mew=1)
            ax.annotate(name, (lon, lat), xytext=(6, 5), textcoords="offset points", color="white",
                        fontsize=size, fontweight="bold", path_effects=halo())  # fmt: skip
    ax.set(xlim=(west, east), ylim=(south, north), aspect=1 / np.cos(np.radians(27.2)))
    ax.axis("off")


def scale_bar(ax, scene: Scene, km: float, size: float, x: float = 0.03, y: float = 0.045) -> None:
    west, east, south, north = scene.extent
    lat = south + y * (north - south)
    start = west + x * (east - west)
    length = km / (111.32 * np.cos(np.radians(lat)))
    ax.plot([start, start + length], [lat, lat], color="white", lw=3, solid_capstyle="butt",
            path_effects=halo(5))  # fmt: skip
    ax.annotate(f"{km:.0f} km", (start + length / 2, lat), xytext=(0, 5), ha="center",
                textcoords="offset points", color="white", fontsize=size, fontweight="bold",
                path_effects=halo())  # fmt: skip


def hero(layers, outline, km2: dict[str, float], dry_share: float, out: Path) -> None:
    scene = Scene(layers)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 9.86), facecolor="white")
    fig.subplots_adjust(left=0.004, right=0.996, top=0.915, bottom=0.045, wspace=0.012)
    notes = {
        BEFORE: f"Before the monsoon: {km2[BEFORE]:,.0f} km² mapped as water "
        f"({dry_share:.0%} dry in the outlines)",
        FLOOD: f"During the flood: {km2[FLOOD]:,.0f} km² mapped as water",
    }
    for ax, (date, note) in zip(axes, notes.items(), strict=True):
        draw(ax, scene, scene.flood(date), outline, 15)
        scale_bar(ax, scene, 25, 14)
        ax.text(0, 1.052, DATES[date], transform=ax.transAxes, fontsize=21, fontweight="bold",
                color=INK)  # fmt: skip
        ax.text(0, 1.016, note, transform=ax.transAxes, fontsize=13.5, color=INK)
    ax = axes[1]
    ax.annotate("N", (0.965, 0.955), (0.965, 0.885), xycoords="axes fraction", ha="center",
                color="white", fontsize=16, fontweight="bold", path_effects=halo(),
                arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2})  # fmt: skip
    fig.text(0.006, 0.014, "Blue: water mapped by TerraMind inside the white outline, rivers and "
             f"lakes included. Background: radar image (VH). {CREDIT} Towns © OpenStreetMap.",
             fontsize=11.5, color="#444444")  # fmt: skip
    save_small(fig, out)


def social(layers, outline, iou: dict[str, float], out: Path) -> None:
    scene = Scene(layers, WIDE)
    fig = plt.figure(figsize=(12.8, 6.4), facecolor=INK)
    ax = fig.add_axes((0, 0, 1, 1))
    draw(ax, scene, scene.flood(TEST), outline, 17, {"Larkana": TOWNS["Larkana"]})
    west, east, south, north = scene.extent
    ratio = (east - west) * np.cos(np.radians(27.2)) / (north - south)
    if ratio > 2:  # fill the card: crop the longer side
        keep = (north - south) * 2 / np.cos(np.radians(27.2))
        ax.set_xlim(east - keep, east)
    else:
        keep = (east - west) * np.cos(np.radians(27.2)) / 2
        ax.set_ylim(north - keep, north)
    shade = np.zeros((256, 1, 4))
    shade[..., :3] = to_rgb(INK)
    y = np.linspace(1, 0, 256)  # top to bottom
    shade[:, 0, 3] = 0.60 * np.clip((0.52 - y) / 0.16, 0, 1)  # the scene stays visible
    top = fig.add_axes((0, 0, 1, 1))
    top.imshow(shade, extent=(0, 1, 0, 1), aspect="auto", interpolation="bilinear")
    top.axis("off")
    text = {"color": "white", "transform": top.transAxes, "path_effects": halo(3)}
    top.text(0.035, 0.235, "Mapping the 2022 Sindh flood", fontsize=46, fontweight="bold", **text)
    top.text(0.035, 0.125, "from Sentinel-1 radar", fontsize=46, fontweight="bold", **text)
    credit = f"{DATES[TEST]}. Blue: mapped water. Towns © OpenStreetMap.\n{CREDIT}"
    top.text(0.035, 0.03, credit, fontsize=13.5, linespacing=1.35, **text)
    top.text(0.965, 0.165, f"{iou[METHOD]:.2f} IoU", fontsize=46, fontweight="bold", ha="right",
             color="#7cc4ff", transform=top.transAxes, path_effects=halo(3))  # fmt: skip
    top.text(0.965, 0.105, "with expert outlines", fontsize=20, ha="right", **text)
    top.text(0.965, 0.045, f"radar threshold: {iou[BASELINE]:.2f}", fontsize=20, ha="right", **text)
    save_small(fig, out)


def gif(
    layers, outline, km2, dry_share, iou, out: Path, width: int = 860, colours: int = 112
) -> None:
    scene = Scene(layers, WIDE)
    dpi = 100
    west, east, south, north = scene.extent
    map_h = width * (north - south) / ((east - west) * np.cos(np.radians(27.2)))
    bar_h = 74
    height = round(map_h + bar_h)
    frames: list[tuple[Image.Image, int]] = []

    def frame(image, title, note, ms, legend=False):
        fig = plt.figure(figsize=(width / dpi, height / dpi), facecolor=INK)
        ax = fig.add_axes((0, 0, 1, map_h / height))
        draw(ax, scene, image, outline, 10)
        scale_bar(ax, scene, 20, 10)
        ax.text(0.992, 0.014, GIF_CREDIT, transform=ax.transAxes, color="white", fontsize=7,
                ha="right", va="bottom", path_effects=halo(2))  # fmt: skip
        fig.text(0.018, 1 - 30 / height, title, color="white", fontsize=16, fontweight="bold")
        if legend:
            x = 0.018
            for colour, label in ((WATER, "water in both"), (FALSE_WATER, "mapped, outlines dry"),
                                  (MISSED, "missed")):  # fmt: skip
                fig.text(x, 1 - 58 / height, "■", color=colour, fontsize=13)
                fig.text(x + 0.022, 1 - 58 / height, label, color="#eeeeee", fontsize=11)
                x += 0.045 + 0.0113 * len(label)
            fig.text(0.985, 1 - 58 / height, note, color="#7cc4ff", fontsize=12, ha="right",
                     fontweight="bold")  # fmt: skip
        else:
            fig.text(0.018, 1 - 58 / height, note, color="#eeeeee", fontsize=12)
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=dpi, facecolor=INK)
        plt.close(fig)
        frames.append((Image.open(buffer).convert("RGB"), ms))

    n = scene.cut("agree").shape[1]
    before = None
    for date in DATES:
        radar, flood = scene.radar(date), scene.flood(date)
        plain = "Radar image. Dark means smooth: calm water, but also dry, flat ground."
        if before is not None:
            frame((before + radar) / 2, DATES[date], plain, 80)
        frame(radar, DATES[date], plain, 1500)
        wet = f"{km2[date]:,.0f} km² mapped as water in the study area (white outline)"
        wet += f", {dry_share:.0%} of it dry in the outlines." if date == BEFORE else "."
        for step in range(1, 5):
            swept = radar.copy()
            swept[:, : n * step // 5] = flood[:, : n * step // 5]
            frame(swept, DATES[date], wet, 90)
        frame(flood, DATES[date], wet, 2600)
        before = flood
    result = f"IoU {iou[METHOD]:.2f} (radar threshold {iou[BASELINE]:.2f})"
    title = f"Checked against outlines drawn by experts, {DATES[TEST]}"
    frame(scene.check(), title, result, 4500, legend=True)

    # one palette for all frames, so nothing flickers; colour patches keep the legend colours
    stack = Image.new("RGB", (width, height * 4 + 90), WATER)
    stack.paste(FALSE_WATER, (0, height * 4 + 30, width, height * 4 + 60))
    stack.paste(MISSED, (0, height * 4 + 60, width, height * 4 + 90))
    for i, k in enumerate((1, 6, 12, len(frames) - 1)):
        stack.paste(frames[k][0], (0, i * height))
    palette = stack.quantize(colours, method=Image.Quantize.MEDIANCUT)
    images = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f, _ in frames]
    images[0].save(out, save_all=True, append_images=images[1:], loop=0, optimize=True,
                   duration=[ms for _, ms in frames])  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--radar", type=Path, default=Path("data/interim/sentinel1"))
    parser.add_argument("--maps", type=Path, default=Path("data/processed/sindh"))
    parser.add_argument("--reports", type=Path, default=Path("reports/sindh"))
    parser.add_argument("--study-area", type=Path, default=Path("configs/study_area.geojson"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/overview_80m.npz"))
    parser.add_argument("--out", type=Path, default=Path("assets"))
    parser.add_argument("--only", choices=("hero", "social", "gif"), nargs="+")
    args = parser.parse_args()
    plt.rcParams.update(FONT)

    area = pd.read_csv(args.reports / "water_km2.csv")
    area = area[(area.method == METHOD) & (area.zone == "Study area")].set_index("date").water_km2
    score = pd.read_csv(args.reports / "scores.csv")
    score = score[
        (score.date == TEST) & (score.scheme == "all_water") & (score.zone == "Study area")
    ]
    iou = score.set_index("method").iou.to_dict()
    cross = pd.read_csv(args.reports / "label_crosstab.csv")
    cross = cross[(cross.method == METHOD) & (cross.zone == "Study area")].set_index("date")
    # share of the May water that lies on ground the experts mark dry even in September
    dry_share = cross.water_on_dry_km2[BEFORE] / area[BEFORE]
    outline = np.asarray(study_area(args.study_area).exterior.coords)
    layers = overviews(args.radar, args.maps, args.cache)

    only = args.only or ("hero", "social", "gif")
    args.out.mkdir(parents=True, exist_ok=True)
    if "hero" in only:
        hero(layers, outline, area.to_dict(), dry_share, args.out / "hero.png")
    if "social" in only:
        social(layers, outline, iou, args.out / "social-preview.png")
    if "gif" in only:
        gif(layers, outline, area.to_dict(), dry_share, iou, args.out / "demo.gif")
    for path in sorted(args.out.glob("*.[pg][ni][gf]")):
        with Image.open(path) as image:
            print(f"{path}  {image.size[0]} x {image.size[1]}  {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

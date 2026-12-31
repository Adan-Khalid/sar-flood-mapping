"""Sen1Floods11 hand-labelled chips: where they live, how files are named, how to load them.

Each chip is 512 x 512 pixels at about 10 m on a latitude-longitude grid (EPSG:4326).
The Sentinel-1 file has two float32 bands in dB: band 1 is VV, band 2 is VH.
The label file is int16: -1 no data, 0 not water, 1 water (permanent water included).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

BUCKET = "sen1floods11"
HAND_PREFIX = "v1.1/data/flood_events/HandLabeled/"
LAYERS = ("S1Hand", "LabelHand", "JRCWaterHand", "S1OtsuLabelHand")
SPLIT_PREFIX = "v1.1/splits/flood_handlabeled/"
SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}
METADATA_OBJECT = "v1.1/Sen1Floods11_Metadata.geojson"

# Event prefix used in file names -> name used in figures and tables.
EVENTS = {
    "Bolivia": "Bolivia",
    "Ghana": "Ghana",
    "India": "India",
    "Mekong": "Cambodia",
    "Nigeria": "Nigeria",
    "Pakistan": "Pakistan",
    "Paraguay": "Paraguay",
    "Somalia": "Somalia",
    "Spain": "Spain",
    "Sri-Lanka": "Sri Lanka",
    "USA": "USA",
}
# Name in the metadata GeoJSON "location" field -> event prefix in file names.
METADATA_LOCATION_TO_EVENT = {"Cambodia": "Mekong"}

GRID_TOLERANCE_DEG = 1e-9
LABEL_NODATA = -1
LABEL_DRY = 0
LABEL_WATER = 1


def chip_id_from_filename(name: str) -> str:
    """'Bolivia_103757_S1Hand.tif' -> 'Bolivia_103757'."""
    stem = Path(name).name
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"not a Sen1Floods11 chip file name: {name}")
    return f"{parts[0]}_{parts[1]}"


def event_of(chip_id: str) -> str:
    """'Sri-Lanka_101973' -> 'Sri-Lanka'. Raises if the event is unknown."""
    event = chip_id.split("_")[0]
    if event not in EVENTS:
        raise ValueError(f"unknown event '{event}' in chip id '{chip_id}'")
    return event


def layer_path(root: Path, layer: str, chip_id: str) -> Path:
    """Local path of one layer of one chip, mirroring the bucket layout."""
    if layer not in LAYERS:
        raise ValueError(f"unknown layer '{layer}'")
    return Path(root) / HAND_PREFIX / layer / f"{chip_id}_{layer}.tif"


@dataclass(frozen=True)
class Chip:
    """One hand-labelled chip in memory."""

    chip_id: str
    vv: np.ndarray  # dB, float32, NaN where missing
    vh: np.ndarray  # dB, float32, NaN where missing
    label: np.ndarray  # int16: -1, 0, 1
    transform: rasterio.Affine
    crs: str

    @property
    def event(self) -> str:
        return event_of(self.chip_id)

    @property
    def valid(self) -> np.ndarray:
        """Pixels with a label and finite radar values in both bands."""
        return (self.label != LABEL_NODATA) & np.isfinite(self.vv) & np.isfinite(self.vh)


def load_chip(root: Path, chip_id: str) -> Chip:
    """Read the Sentinel-1 bands and the hand label of one chip and check they line up."""
    s1_path = layer_path(root, "S1Hand", chip_id)
    label_path = layer_path(root, "LabelHand", chip_id)
    with rasterio.open(s1_path) as src:
        if src.count != 2:
            raise ValueError(f"{s1_path.name}: expected 2 bands (VV, VH), found {src.count}")
        s1 = src.read().astype(np.float32)
        nodata = src.nodata
        transform, crs, shape = src.transform, src.crs, (src.height, src.width)
    with rasterio.open(label_path) as src:
        label = src.read(1).astype(np.int16)
        # Tolerance 1e-9 degrees (about 0.1 mm): the files differ by float rounding only.
        if (src.height, src.width) != shape or not src.transform.almost_equals(
            transform, precision=GRID_TOLERANCE_DEG
        ):
            raise ValueError(f"{chip_id}: radar and label grids differ")
    if nodata is not None and not np.isnan(nodata):
        s1[s1 == nodata] = np.nan
    return Chip(
        chip_id=chip_id,
        vv=s1[0],
        vh=s1[1],
        label=label,
        transform=transform,
        crs=crs.to_string() if crs else "",
    )


def read_split_ids(root: Path) -> dict[str, list[str]]:
    """Chip ids listed in each official split file (first column holds the S1 file name)."""
    out = {}
    for split, fname in SPLIT_FILES.items():
        lines = (Path(root) / SPLIT_PREFIX / fname).read_text(encoding="utf-8").splitlines()
        out[split] = [chip_id_from_filename(line.split(",")[0]) for line in lines if line.strip()]
    return out


def water_fraction(label: np.ndarray) -> float:
    """Share of labelled pixels that are water; NaN if nothing is labelled."""
    labelled = label != LABEL_NODATA
    n = int(labelled.sum())
    return float((label[labelled] == LABEL_WATER).sum() / n) if n else float("nan")

"""Tests for chip naming, loading and label statistics, on small synthetic GeoTIFFs."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from sarflood.sen1floods11 import (
    EVENTS,
    chip_id_from_filename,
    event_of,
    layer_path,
    load_chip,
    water_fraction,
)

PIXEL_DEG = 8.9831528e-05


def write_chip(root: Path, chip_id: str, vv, vh, label, transform=None, label_transform=None):
    transform = transform or from_origin(67.0, 27.0, PIXEL_DEG, PIXEL_DEG)
    label_transform = label_transform or transform
    s1 = layer_path(root, "S1Hand", chip_id)
    lab = layer_path(root, "LabelHand", chip_id)
    s1.parent.mkdir(parents=True, exist_ok=True)
    lab.parent.mkdir(parents=True, exist_ok=True)
    h, w = label.shape
    profile = {"driver": "GTiff", "height": h, "width": w, "crs": "EPSG:4326"}
    with rasterio.open(
        s1, "w", count=2, dtype="float32", transform=transform, nodata=np.nan, **profile
    ) as dst:
        dst.write(np.stack([vv, vh]).astype("float32"))
    with rasterio.open(
        lab, "w", count=1, dtype="int16", transform=label_transform, **profile
    ) as dst:
        dst.write(label.astype("int16"), 1)


def test_chip_id_and_event_parsing():
    assert chip_id_from_filename("Bolivia_103757_S1Hand.tif") == "Bolivia_103757"
    assert chip_id_from_filename("some/dir/Sri-Lanka_713926_LabelHand.tif") == "Sri-Lanka_713926"
    assert event_of("Mekong_16233") == "Mekong"
    assert EVENTS["Mekong"] == "Cambodia"
    assert len(EVENTS) == 11
    with pytest.raises(ValueError):
        event_of("Atlantis_1")
    with pytest.raises(ValueError):
        chip_id_from_filename("notachip.tif")


def test_water_fraction_ignores_unlabelled_pixels():
    label = np.array([[1, 0], [-1, -1]])
    assert water_fraction(label) == pytest.approx(0.5)
    assert np.isnan(water_fraction(np.full((2, 2), -1)))


def test_load_chip_reads_bands_and_valid_mask(tmp_path):
    vv = np.full((4, 4), -10.0)
    vh = np.full((4, 4), -20.0)
    vh[0, 0] = np.nan
    label = np.zeros((4, 4))
    label[1, :] = 1
    label[3, 3] = -1
    write_chip(tmp_path, "Ghana_1", vv, vh, label)

    chip = load_chip(tmp_path, "Ghana_1")
    assert chip.event == "Ghana"
    assert chip.crs == "EPSG:4326"
    assert chip.vv.shape == (4, 4)
    assert np.nanmax(chip.vh) == pytest.approx(-20.0)
    assert not chip.valid[0, 0]  # radar value missing
    assert not chip.valid[3, 3]  # not labelled
    assert chip.valid.sum() == 14


def test_load_chip_tolerates_rounding_but_rejects_real_grid_shift(tmp_path):
    vv = vh = np.zeros((4, 4))
    label = np.zeros((4, 4))
    base = from_origin(67.0, 27.0, PIXEL_DEG, PIXEL_DEG)
    rounding = from_origin(67.0, 27.0, PIXEL_DEG + 6e-18, PIXEL_DEG)
    write_chip(tmp_path, "USA_1", vv, vh, label, transform=base, label_transform=rounding)
    load_chip(tmp_path, "USA_1")  # float rounding only: accepted

    shifted = from_origin(67.0 + PIXEL_DEG, 27.0, PIXEL_DEG, PIXEL_DEG)  # one pixel off
    write_chip(tmp_path, "USA_2", vv, vh, label, transform=base, label_transform=shifted)
    with pytest.raises(ValueError, match="grids differ"):
        load_chip(tmp_path, "USA_2")

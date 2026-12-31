"""Tests for the network inputs, the masked loss, the training loop and the shared scoring."""

import numpy as np
import pytest
import torch
from rasterio.transform import from_origin
from torch.utils.data import DataLoader

from sarflood.data import ChipDataset, Normaliser, augment, chip_tensors
from sarflood.evaluation import chip_counts, summarise
from sarflood.models import build_unet
from sarflood.sen1floods11 import Chip
from sarflood.train import TrainConfig, fit, masked_bce_dice, predict_probability

PX = 8.9831528e-05


def synthetic_chip(cid="Ghana_1", size=64, seed=0, water_db=-24.0, dry_db=-14.0):
    """A chip with a water band in the middle rows, plus speckle-like noise."""
    rng = np.random.default_rng(seed)
    label = np.zeros((size, size), dtype=np.int16)
    label[size // 3 : 2 * size // 3, :] = 1
    label[:2, :2] = -1
    vh = np.where(label == 1, water_db, dry_db) + rng.normal(0, 1.5, label.shape)
    vv = vh + 7.0
    vv[5, 5] = np.nan
    return Chip(cid, vv.astype(np.float32), vh.astype(np.float32), label,
                from_origin(68.0, 27.0, PX, PX), "EPSG:4326")  # fmt: skip


def test_normaliser_uses_only_given_chips_and_fills_missing_with_zero():
    a, b = synthetic_chip(seed=1), synthetic_chip(seed=2, water_db=-30, dry_db=-20)
    norm_a = Normaliser.fit([a])
    norm_ab = Normaliser.fit([a, b])
    assert norm_a.mean != norm_ab.mean
    x = norm_a.apply(a)
    assert x.shape == (2, 64, 64)
    assert x[0, 5, 5] == 0.0  # missing VV value
    valid = a.valid
    assert abs(float(x[1][valid].mean())) < 0.05  # VH roughly zero-mean after normalising


def test_augment_keeps_input_label_and_mask_aligned():
    chip = synthetic_chip()
    x, y, m = chip_tensors(chip, Normaliser.fit([chip]))
    for k in range(4):
        for flip in (False, True):
            xa, ya, ma = augment(x, y, m, k, flip)
            # water pixels stay the dark ones in VH after any rotation or flip
            assert xa[1][ya == 1].mean() < xa[1][ya == 0].mean()
            assert ma.sum() == m.sum()


def test_masked_loss_ignores_labels_under_the_mask():
    torch.manual_seed(1)
    logits = torch.randn(1, 1, 4, 4)
    target = (torch.rand(1, 1, 4, 4) > 0.5).float()
    mask = torch.ones(1, 1, 4, 4)
    mask[..., 0, 0] = 0.0
    flipped = target.clone()
    flipped[..., 0, 0] = 1.0 - flipped[..., 0, 0]  # change only the masked pixel's label
    base = masked_bce_dice(logits, target, mask)
    changed = masked_bce_dice(logits, flipped, mask)
    assert torch.isfinite(base)
    assert changed.item() == pytest.approx(base.item(), rel=1e-6)
    unmasked = masked_bce_dice(logits, flipped, torch.ones(1, 1, 4, 4))
    assert unmasked.item() != pytest.approx(base.item(), rel=1e-3)


def test_unet_learns_a_trivial_water_band_on_cpu():
    torch.manual_seed(0)
    chips = [synthetic_chip(f"Ghana_{i}", seed=i) for i in range(6)]
    norm = Normaliser.fit(chips[:4])
    train = DataLoader(ChipDataset(chips[:4], norm, train=True), batch_size=2, shuffle=True)
    valid = DataLoader(ChipDataset(chips[4:], norm, train=False), batch_size=2)
    cfg = TrainConfig(encoder="resnet18", encoder_weights=None, epochs=8, lr=3e-3, patience=8)
    model, history = fit(build_unet("resnet18", None), train, valid, cfg, torch.device("cpu"),
                         log=lambda *_: None)  # fmt: skip
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    x, _, _ = chip_tensors(chips[5], norm)
    prob = predict_probability(model, x, torch.device("cpu"))
    assert prob.shape == (64, 64)
    counts = chip_counts(prob > 0.5, chips[5])
    assert summarise([counts], "unet", "vv+vh", "test")["iou"] > 0.5


def test_chip_counts_area_and_valid_mask():
    chip = synthetic_chip()
    perfect = chip.label == 1
    c = chip_counts(perfect, chip)
    assert c["fp"] == 0 and c["fn"] == 0
    assert c["pred_m2"] == pytest.approx(c["label_m2"])
    s = summarise([c], "x", "vh", "Ghana")
    assert s["iou"] == pytest.approx(1.0)
    assert s["area_error_km2"] == pytest.approx(0.0)


def test_lee_filtered_chip_keeps_mask_and_reduces_speckle():
    from sarflood.data import lee_filtered
    from sarflood.speckle import db_to_linear, estimate_enl

    chip = synthetic_chip(size=64, seed=7)
    filtered = lee_filtered(chip, size=7, enl=4.4)
    assert filtered.chip_id == chip.chip_id
    np.testing.assert_array_equal(filtered.valid, chip.valid)
    dry = (chip.label == 0) & chip.valid
    assert estimate_enl(db_to_linear(filtered.vh[dry])) > estimate_enl(db_to_linear(chip.vh[dry]))

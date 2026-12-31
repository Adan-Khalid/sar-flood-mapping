from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml

from sarflood.models import TERRAMIND_S1GRD_MEAN, TERRAMIND_S1GRD_STD, build_model, load_trained
from sarflood.train import TrainConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", ["unet_resnet34", "unet_resnet34_lee", "terramind_v1_base"])
def test_configs_parse_into_train_config(name):
    cfg = TrainConfig(**yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8")))
    assert cfg.name == name
    assert cfg.model in ("unet", "terramind")
    assert cfg.threshold == 0.5 and cfg.patience == 10 and cfg.epochs == 60


def test_old_unet_configs_without_model_key_still_build():
    config = {"encoder": "resnet34", "encoder_weights": "imagenet"}  # files saved before 19 Nov
    model = build_model(config, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 2, 64, 64)).shape == (1, 1, 64, 64)


def test_saved_model_round_trip(tmp_path):
    cfg = TrainConfig(encoder_weights=None)
    model = build_model(asdict(cfg)).eval()
    norm = {"mean": (-10.0, -17.0), "std": (4.0, 5.0)}
    torch.save({"state_dict": model.state_dict(), "normaliser": norm, "config": asdict(cfg)},
               tmp_path / "m.pt")  # fmt: skip
    loaded, normaliser, config = load_trained(tmp_path / "m.pt")
    x = torch.randn(1, 2, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
    assert normaliser.mean == (-10.0, -17.0) and config["model"] == "unet"


def test_terramind_statistics_are_vv_then_vh_in_db():
    assert TERRAMIND_S1GRD_MEAN[0] > TERRAMIND_S1GRD_MEAN[1]  # VH is darker than VV
    assert all(s > 0 for s in TERRAMIND_S1GRD_STD)


def test_terramind_gives_one_logit_per_pixel():
    pytest.importorskip("terratorch")
    config = asdict(TrainConfig(model="terramind", pretrained=False))
    model = build_model(config).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 2, 64, 64))
    assert out.shape == (2, 1, 64, 64)

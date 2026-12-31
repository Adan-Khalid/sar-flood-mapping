"""Segmentation networks: a U-Net with a ResNet encoder, and TerraMind with a U-Net decoder.

Both take the same input, VV and VH in dB clipped and standardised (B, 2, H, W), and return one
water logit per pixel (B, 1, H, W), so the training loop, the loss and the scoring are shared.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn

from sarflood.data import Normaliser

# Standardisation used when TerraMind was pretrained, for Sentinel-1 GRD in dB (VV, VH). From
# configs/terramind_v1_base_sen1floods11.yaml in https://github.com/IBM/terramind.
TERRAMIND_S1GRD_MEAN = (-12.599, -20.293)
TERRAMIND_S1GRD_STD = (5.195, 5.890)


def build_unet(encoder: str = "resnet34", weights: str | None = "imagenet") -> nn.Module:
    """U-Net with a ResNet encoder, 2 input bands (VV, VH) and 1 output (water logit).

    With ImageNet weights, segmentation_models_pytorch adapts the first convolution from 3 to
    2 input channels; the rest of the encoder keeps its pretrained filters.
    """
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=2, classes=1)


class TerraMindSegmenter(nn.Module):
    """TerraMind encoder on Sentinel-1 GRD only, with the U-Net decoder of the published
    Sen1Floods11 recipe, and one water logit as output.

    The encoder cuts the image into 16 x 16 pixel patches, so sides must divide by 16 (512 and
    1,152 do). Layers `neck_indices` of the transformer are reshaped into feature maps,
    upsampled into a four-level pyramid and decoded like a U-Net (TerraTorch's
    EncoderDecoderFactory). Needs the optional `terramind` dependency group (terratorch).
    """

    def __init__(
        self,
        backbone: str = "terramind_v1_base",
        pretrained: bool = True,
        neck_indices: tuple[int, ...] = (2, 5, 8, 11),
        decoder_channels: tuple[int, ...] = (512, 256, 128, 64),
        head_dropout: float = 0.1,
    ):
        super().__init__()
        from terratorch.models import EncoderDecoderFactory  # optional dependency

        self.net = EncoderDecoderFactory().build_model(
            task="segmentation",
            backbone=backbone,
            backbone_pretrained=pretrained,
            backbone_modalities=["S1GRD"],
            necks=[
                {"name": "SelectIndices", "indices": list(neck_indices)},
                {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                {"name": "LearnedInterpolateToPyramidal"},
            ],
            decoder="UNetDecoder",
            decoder_channels=list(decoder_channels),
            head_dropout=head_dropout,
            num_classes=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        out = getattr(out, "output", out)
        # TerraTorch drops the class axis when there is one class; the loss expects (B, 1, H, W)
        return out[:, None] if out.ndim == 3 else out


def build_model(config: dict, pretrained: bool | None = None) -> nn.Module:
    """The network described by a training config (as saved in every model file).

    `pretrained` overrides the config, for example False when trained weights are loaded next.
    """
    kind = config.get("model", "unet")
    if kind == "unet":
        weights = config.get("encoder_weights") if pretrained in (None, True) else None
        return build_unet(config["encoder"], weights)
    if kind == "terramind":
        return TerraMindSegmenter(
            backbone=config["backbone"],
            pretrained=config["pretrained"] if pretrained is None else pretrained,
            neck_indices=tuple(config["neck_indices"]),
            decoder_channels=tuple(config["decoder_channels"]),
            head_dropout=config["head_dropout"],
        )
    raise ValueError(f"unknown model {kind!r}")


def load_trained(path: Path) -> tuple[nn.Module, Normaliser, dict]:
    """A saved model in evaluation mode, its normaliser and its training config, on the CPU.

    The first model files store the normaliser as numpy floats; only those types are allowed
    instead of switching off the safe loader.
    """
    numpy_scalars = [np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(numpy_scalars):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    norm = ckpt["normaliser"]
    return model, Normaliser(tuple(norm["mean"]), tuple(norm["std"])), ckpt["config"]

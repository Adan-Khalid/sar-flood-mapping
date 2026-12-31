"""Training loop for the water segmentation networks.

Loss: binary cross-entropy plus soft Dice, both computed only on valid pixels (label -1 and
missing radar values are ignored). Model selection: the epoch with the best pooled water IoU on
the validation chips, which come from the training events only. Early stopping after `patience`
epochs without improvement.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from sarflood.metrics import scores


@dataclass
class TrainConfig:
    name: str = "unet_resnet34"
    model: str = "unet"  # "unet" or "terramind"
    encoder: str = "resnet34"  # U-Net only
    encoder_weights: str | None = "imagenet"  # U-Net only
    backbone: str = "terramind_v1_base"  # TerraMind only
    pretrained: bool = True  # TerraMind only: load the published pretrained weights
    neck_indices: tuple[int, ...] = (2, 5, 8, 11)  # TerraMind only: transformer layers used
    decoder_channels: tuple[int, ...] = (512, 256, 128, 64)  # TerraMind only
    head_dropout: float = 0.1  # TerraMind only
    normaliser: str = "fit"  # "fit": statistics of the training chips; "terramind": pretraining
    epochs: int = 60
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    dice_weight: float = 1.0
    patience: int = 10
    seed: int = 42
    num_workers: int = 2
    amp: bool = True
    threshold: float = 0.5
    speckle_filter: str | None = None  # None, or "lee": filter every chip before training
    lee_size: int = 7
    lee_enl: float = 4.4


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_bce_dice(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, dice_weight: float = 1.0
) -> torch.Tensor:
    """BCE + soft Dice over valid pixels only. Dice is computed over the whole batch, so a batch
    of chips without water still gives a defined value."""
    m = mask.float()
    n = m.sum().clamp(min=1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * m).sum() / n
    p = torch.sigmoid(logits) * m
    t = target * m
    dice = 1.0 - (2.0 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
    return bce + dice_weight * dice


@torch.no_grad()
def pooled_counts(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float):
    """Pooled TP, FP, FN, TN over a loader (for validation)."""
    model.eval()
    tp = fp = fn = tn = 0.0
    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device).bool()
        pred = torch.sigmoid(model(x)) > threshold
        truth = y > 0.5
        tp += float((pred & truth & m).sum())
        fp += float((pred & ~truth & m).sum())
        fn += float((~pred & truth & m).sum())
        tn += float((~pred & ~truth & m).sum())
    return tp, fp, fn, tn


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    log=print,
) -> tuple[nn.Module, list[dict]]:
    """Train with AdamW and a cosine schedule; return the best model (by validation IoU)."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_iou, best_state, best_epoch, history = -1.0, None, -1, []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        start, losses = time.perf_counter(), []
        for x, y, m in train_loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = masked_bce_dice(logits.float(), y, m, cfg.dice_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        val = scores(*pooled_counts(model, valid_loader, device, cfg.threshold))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "valid_iou": val["iou"],
            "valid_f1": val["f1"],
            "lr": opt.param_groups[0]["lr"],
            "seconds": round(time.perf_counter() - start, 1),
        }
        history.append(row)
        log(
            f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  valid IoU {val['iou']:.4f}  "
            f"{row['seconds']:.0f} s"
        )
        if val["iou"] > best_iou:
            best_iou, best_epoch = val["iou"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            log(f"early stop: no improvement for {cfg.patience} epochs (best epoch {best_epoch})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_probability(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Water probability for one chip (2, H, W) -> (H, W)."""
    model.eval()
    logits = model(torch.from_numpy(x)[None].to(device))
    return torch.sigmoid(logits)[0, 0].float().cpu().numpy()

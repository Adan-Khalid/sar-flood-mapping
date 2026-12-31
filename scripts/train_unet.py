"""Train and test a network (U-Net or TerraMind) on Sen1Floods11, leaving out each event in turn.

The network comes from the config (`model: unet` or `model: terramind`); everything else is
shared: chips, folds, augmentation, loss, early stopping and scoring. The official split can also
be run, only to compare with published numbers, and `--folds final` trains the two models used
on the Sindh 2022 scenes: one on all 11 events and one without the Pakistan 2017 chips (no test
set; the Sindh scenes are never used for training or tuning).

For every fold: set the normaliser (fitted on the training chips, or TerraMind's own
pretraining statistics), train with early stopping on the validation chips (training events
only), then predict the held-out event and score it with the same code as the threshold
baselines (sarflood/evaluation.py).

Outputs, under --out (default reports/unet/<config name>):
  per_chip.csv, per_event.csv, history_<fold>.csv, run_info.json
Model weights go to models/<name of the --out folder>/<fold>.pt (not in git), so two runs with
the same config but different seeds keep separate weights, and models/<run> always matches
the reports folder of the run. --no-save skips the weights (TerraMind files are about 400 MB).

Usage:
    uv run python -I scripts/train_unet.py --config configs/unet_resnet34.yaml --folds all
    uv run python -I scripts/train_unet.py --config configs/unet_resnet34.yaml --folds official
    uv run python -I scripts/train_unet.py --config configs/unet_resnet34.yaml --folds final
    uv run --group terramind python -I scripts/train_unet.py \
        --config configs/terramind_v1_base.yaml --folds all --out reports/terramind/loeo --no-save
    # quick check on a CPU: one event, few chips, two epochs
    uv run python -I scripts/train_unet.py --config configs/unet_resnet34.yaml \
        --folds Bolivia --max-train-chips 16 --epochs 2 --num-workers 0 --out reports/unet/smoke
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from sarflood.data import ChipDataset, Normaliser, chip_tensors, lee_filtered
from sarflood.evaluation import chip_counts, summarise
from sarflood.models import TERRAMIND_S1GRD_MEAN, TERRAMIND_S1GRD_STD, build_model
from sarflood.sen1floods11 import load_chip, read_split_ids
from sarflood.splits import Fold, all_events_fold, check_folds, leave_one_event_out
from sarflood.train import TrainConfig, fit, predict_probability, set_seed


def official_folds(root: Path) -> list[Fold]:
    ids = read_split_ids(root)
    return [
        Fold("official_test", tuple(ids["train"]), tuple(ids["valid"]), tuple(ids["test"])),
        Fold("official_bolivia", tuple(ids["train"]), tuple(ids["valid"]), tuple(ids["bolivia"])),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--folds", default="all", help="all, official, final, or event names (comma-separated)"
    )
    parser.add_argument("--root", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="override the config seed")
    parser.add_argument("--max-train-chips", type=int, default=None, help="for quick checks only")
    parser.add_argument("--no-save", action="store_true", help="do not save model weights")
    args = parser.parse_args()

    cfg = TrainConfig(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if args.epochs is not None:
        cfg = replace(cfg, epochs=args.epochs)
    if args.num_workers is not None:
        cfg = replace(cfg, num_workers=args.num_workers)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if cfg.normaliser not in ("fit", "terramind"):
        raise SystemExit(f"unknown normaliser {cfg.normaliser!r}")
    if cfg.speckle_filter not in (None, "lee"):
        raise SystemExit(f"unknown speckle_filter {cfg.speckle_filter!r}")
    out = args.out or Path("reports/unet") / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    model_dir = args.models / out.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    chip_ids = sorted(pd.read_csv("reports/data/chip_stats.csv")["chip_id"])
    if args.folds == "official":
        folds = official_folds(args.root)
    elif args.folds == "final":
        folds = [
            all_events_fold(chip_ids, seed=cfg.seed, name="final"),
            all_events_fold(
                chip_ids, exclude_events=("Pakistan",), seed=cfg.seed, name="final_no_pakistan"
            ),
        ]
    else:
        folds = leave_one_event_out(chip_ids, seed=cfg.seed)
        check_folds(folds, chip_ids)
        if args.folds != "all":
            wanted = set(args.folds.split(","))
            folds = [f for f in folds if f.test_event in wanted]
    print(f"device {device}, {len(folds)} fold(s), config {cfg.name}")

    chips = {c: load_chip(args.root, c) for c in chip_ids}
    if cfg.speckle_filter == "lee":
        print(f"Lee filter on every chip ({cfg.lee_size} x {cfg.lee_size}, ENL {cfg.lee_enl})")
        chips = {c: lee_filtered(chip, cfg.lee_size, cfg.lee_enl) for c, chip in chips.items()}
    per_chip, per_event, info = [], [], {"folds": {}}
    for fold in folds:
        set_seed(cfg.seed)
        train_ids = list(fold.train)
        if args.max_train_chips:
            rng = np.random.default_rng(cfg.seed)
            train_ids = sorted(rng.choice(train_ids, args.max_train_chips, replace=False))
        train_chips = [chips[c] for c in train_ids]
        if cfg.normaliser == "terramind":  # the statistics the pretrained weights expect
            norm = Normaliser(TERRAMIND_S1GRD_MEAN, TERRAMIND_S1GRD_STD)
        else:
            norm = Normaliser.fit(train_chips)
        gen = torch.Generator().manual_seed(cfg.seed)
        train_loader = DataLoader(
            ChipDataset(train_chips, norm, train=True),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            generator=gen,
            drop_last=len(train_chips) > cfg.batch_size,
        )
        valid_loader = DataLoader(
            ChipDataset([chips[c] for c in fold.valid], norm, train=False),
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
        )
        print(f"\n== fold {fold.test_event}: train {len(train_ids)}, valid {len(fold.valid)}, "
              f"test {len(fold.test)} chips")  # fmt: skip
        start = time.perf_counter()
        model = build_model(asdict(cfg))
        model, history = fit(model, train_loader, valid_loader, cfg, device)
        minutes = (time.perf_counter() - start) / 60
        pd.DataFrame(history).to_csv(out / f"history_{fold.test_event}.csv", index=False)
        if not args.no_save:
            model_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "normaliser": asdict(norm),
                    "config": asdict(cfg),
                },
                model_dir / f"{fold.test_event}.pt",
            )

        rows = []
        for cid in fold.test:
            x, _, _ = chip_tensors(chips[cid], norm)
            prob = predict_probability(model, x, device)
            r = chip_counts(prob > cfg.threshold, chips[cid])
            r.update(chip_id=cid, event=chips[cid].event, fold=fold.test_event)
            rows.append(r)
        per_chip += rows
        best = max(history, key=lambda h: h["valid_iou"])
        info["folds"][fold.test_event] = {
            "minutes": round(minutes, 2),
            "epochs_run": len(history),
            "best_epoch": best["epoch"],
            "best_valid_iou": best["valid_iou"],
            "train_chips": len(train_ids),
            "valid_chips": len(fold.valid),
            "normaliser": asdict(norm),
        }
        if rows:  # final models have no test chips
            result = summarise(rows, cfg.name, "vv+vh", fold.test_event)
            per_event.append(result)
            info["folds"][fold.test_event]["test_iou"] = result["iou"]
            print(f"fold {fold.test_event}: test IoU {result['iou']:.4f}  ({minutes:.1f} min)")
        else:
            print(f"model {fold.test_event}: trained ({minutes:.1f} min), no test chips")
        # Written after every fold, so a session that runs out of time keeps the folds done.
        if per_chip:
            pd.DataFrame(per_chip).to_csv(out / "per_chip.csv", index=False, float_format="%.4f")
            pd.DataFrame(per_event).to_csv(out / "per_event.csv", index=False)
        info.update(
            config=asdict(cfg),
            folds_arg=args.folds,
            folds_done=len(info["folds"]),
            folds_planned=len(folds),
            max_train_chips=args.max_train_chips,
            device=str(device),
            gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            torch=torch.__version__,
            python=platform.python_version(),
        )
        (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    if per_event:
        table = pd.DataFrame(per_event)[["scope", "iou", "f1", "area_error_pct"]]
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()

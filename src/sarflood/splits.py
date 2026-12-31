"""Leave-one-event-out folds: each flood event is the test set once, never seen in training.

Inside a fold, validation chips (for early stopping of networks) come only from the training
events: a fixed random share of each training event's chips, so every training event is
represented. Nothing from the test event is used for training, validation, normalisation
statistics or threshold tuning.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from sarflood.sen1floods11 import event_of


@dataclass(frozen=True)
class Fold:
    test_event: str
    train: tuple[str, ...]
    valid: tuple[str, ...]
    test: tuple[str, ...]

    @property
    def train_events(self) -> set[str]:
        return {event_of(c) for c in self.train + self.valid}


def group_by_event(chip_ids: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(chip_ids):
        groups[event_of(cid)].append(cid)
    return dict(groups)


def validation_subsets(
    groups: dict[str, list[str]], valid_fraction: float, seed: int
) -> dict[str, set[str]]:
    """One fixed validation subset per event, so a chip's role never depends on the fold."""
    if not 0.0 <= valid_fraction < 1.0:
        raise ValueError("valid_fraction must be in [0, 1)")
    rng = np.random.default_rng(seed)
    valid_of: dict[str, set[str]] = {}
    for event in sorted(groups):
        chips = groups[event]
        n_valid = int(round(valid_fraction * len(chips)))
        if valid_fraction > 0 and len(chips) > 1:
            n_valid = max(1, n_valid)
        picked = rng.choice(len(chips), size=n_valid, replace=False) if n_valid else []
        valid_of[event] = {chips[i] for i in picked}
    return valid_of


def all_events_fold(
    chip_ids: list[str],
    exclude_events: tuple[str, ...] = (),
    valid_fraction: float = 0.15,
    seed: int = 42,
    name: str = "final",
) -> Fold:
    """Train on every event (minus any excluded), for a model applied to new scenes.

    There is no test set: this model is used on the Sindh 2022 scenes, which are never used for
    training or tuning. The validation chips are the same ones the leave-one-event-out folds use.
    """
    groups = group_by_event(chip_ids)
    unknown = set(exclude_events) - set(groups)
    if unknown:
        raise ValueError(f"unknown events to exclude: {sorted(unknown)}")
    valid_of = validation_subsets(groups, valid_fraction, seed)
    train, valid = [], []
    for event, chips in sorted(groups.items()):
        if event in exclude_events:
            continue
        for cid in chips:
            (valid if cid in valid_of[event] else train).append(cid)
    return Fold(name, tuple(train), tuple(valid), ())


def leave_one_event_out(
    chip_ids: list[str], valid_fraction: float = 0.15, seed: int = 42
) -> list[Fold]:
    """One fold per event, sorted by event name. Deterministic for a given seed."""
    groups = group_by_event(chip_ids)
    valid_of = validation_subsets(groups, valid_fraction, seed)

    folds = []
    for test_event in sorted(groups):
        train, valid = [], []
        for event, chips in sorted(groups.items()):
            if event == test_event:
                continue
            for cid in chips:
                (valid if cid in valid_of[event] else train).append(cid)
        folds.append(Fold(test_event, tuple(train), tuple(valid), tuple(groups[test_event])))
    return folds


def check_folds(folds: list[Fold], chip_ids: list[str]) -> None:
    """Raise if any fold leaks the test event, or if chips are lost or used twice as test."""
    all_ids = set(chip_ids)
    tested = []
    for fold in folds:
        train, valid, test = set(fold.train), set(fold.valid), set(fold.test)
        if train & valid or train & test or valid & test:
            raise AssertionError(f"fold {fold.test_event}: a chip has two roles")
        if fold.test_event in fold.train_events:
            raise AssertionError(f"fold {fold.test_event}: test event appears in training")
        if {event_of(c) for c in test} != {fold.test_event}:
            raise AssertionError(f"fold {fold.test_event}: test set mixes events")
        if train | valid | test != all_ids:
            raise AssertionError(f"fold {fold.test_event}: chips missing")
        tested += list(test)
    if sorted(tested) != sorted(all_ids):
        raise AssertionError("each chip must be in exactly one test set")

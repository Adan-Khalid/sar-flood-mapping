"""Leakage tests for the leave-one-event-out folds."""

import pytest

from sarflood.splits import all_events_fold, check_folds, leave_one_event_out

CHIPS = (
    [f"Bolivia_{i}" for i in range(15)]
    + [f"Ghana_{i}" for i in range(53)]
    + [f"Pakistan_{i}" for i in range(28)]
    + [f"Sri-Lanka_{i}" for i in range(42)]
)


def test_one_fold_per_event_and_no_leakage():
    folds = leave_one_event_out(CHIPS)
    assert [f.test_event for f in folds] == ["Bolivia", "Ghana", "Pakistan", "Sri-Lanka"]
    check_folds(folds, CHIPS)
    for fold in folds:
        assert fold.test_event not in fold.train_events
        assert all(c.startswith(fold.test_event + "_") for c in fold.test)


def test_validation_comes_from_every_training_event():
    folds = leave_one_event_out(CHIPS, valid_fraction=0.15)
    pakistan = next(f for f in folds if f.test_event == "Pakistan")
    valid_events = {c.split("_")[0] for c in pakistan.valid}
    assert valid_events == {"Bolivia", "Ghana", "Sri-Lanka"}
    assert len(pakistan.valid) == round(0.15 * 15) + round(0.15 * 53) + round(0.15 * 42)


def test_folds_are_deterministic_and_seed_dependent():
    assert leave_one_event_out(CHIPS, seed=1) == leave_one_event_out(CHIPS, seed=1)
    assert leave_one_event_out(CHIPS, seed=1) != leave_one_event_out(CHIPS, seed=2)


def test_all_events_fold_reuses_validation_chips_and_excludes_events():
    folds = leave_one_event_out(CHIPS)
    final = all_events_fold(CHIPS)
    assert final.test == ()
    assert {c.split("_")[0] for c in final.train} == {"Bolivia", "Ghana", "Pakistan", "Sri-Lanka"}
    # The same validation chips as in the leave-one-event-out folds.
    assert set(final.valid) == set().union(*(f.valid for f in folds))
    assert not set(final.train) & set(final.valid)
    assert len(final.train) + len(final.valid) == len(CHIPS)

    no_pak = all_events_fold(CHIPS, exclude_events=("Pakistan",), name="final_no_pakistan")
    assert not any(c.startswith("Pakistan_") for c in no_pak.train + no_pak.valid)
    assert no_pak.test_event == "final_no_pakistan"
    with pytest.raises(ValueError):
        all_events_fold(CHIPS, exclude_events=("Atlantis",))


def test_check_folds_catches_a_leak():
    folds = leave_one_event_out(CHIPS)
    bad = folds[0].__class__(
        folds[0].test_event, folds[0].train + (folds[0].test[0],), folds[0].valid, folds[0].test
    )
    with pytest.raises(AssertionError):
        check_folds([bad] + folds[1:], CHIPS)

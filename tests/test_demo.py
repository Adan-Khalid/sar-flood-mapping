"""The bundled sample gives the scores stored in reports/demo and matches the full-scene run."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("demo", ROOT / "scripts" / "demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo.run(ROOT / "data/sample", ROOT / "reports/sindh/frozen_settings.json")[0]


def test_demo_reproduces_the_stored_scores(table):
    stored = pd.read_csv(ROOT / "reports/demo/sindh_sample_scores.csv")
    pd.testing.assert_frame_equal(table, stored, check_dtype=False, atol=1e-4)


def test_threshold_from_scratch_matches_the_full_scene_run(table):
    # the only differences come from rounding to 0.01 dB and from windows cut at the block edge
    assert table.same_as_full_run.iloc[0] > 0.999


def test_sample_scores_match_the_record_of_how_it_was_picked(table):
    record = json.loads((ROOT / "data/sample/sample.json").read_text(encoding="utf-8"))
    expected = [v["sample"] for v in record["all_water_iou"].values()]
    assert table.iou.tolist() == pytest.approx(expected, abs=2e-3)

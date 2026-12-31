# Project plan

What this project set out to do, how it is built, and what changed on the way. Results are in the [README](../README.md) and `EXPERIMENTS.md`; sources for the facts below are in `RESEARCH_LOG.md` and `DATA_CARD.md`.

## 1. Problem

In August and September 2022, monsoon rain flooded large parts of Sindh, Pakistan. Cloud hides the ground from optical satellites during a flood. Radar satellites such as Sentinel-1 send their own signal and see through cloud, day and night. Calm water reflects that signal away from the satellite, so flooded land looks dark.

Turning the dark area into a map is harder than it looks:

- Radar images are grainy (speckle), so single pixels are noisy.
- Dry, smooth ground, roads and radar shadow are dark too.
- Flooded crops and towns can look bright.
- Rivers and lakes are water but not flood.
- A model trained on floods in some countries may fail somewhere else.

**Who would use it:** mapping teams who need a first estimate of where the water is and how many square kilometres it covers. The maps here are a study, not a service.

## 2. Question

On floods left out of training, including the 2022 Sindh flood, does a fine-tuned pretrained Earth-observation model (TerraMind) map water from Sentinel-1 better than a U-Net, and how much do both gain over a radar threshold? A second question: does Lee filtering help the threshold more than the networks? These are candidate research questions; the related work is in `RESEARCH_LOG.md`, sections 5 and 7.

## 3. Not part of this project

- Flood depth, damage or population estimates.
- A real-time or operational service.
- Optical images as model input: the point is mapping through cloud.

## 4. Code

| Part | What it does |
| --- | --- |
| `snap/s1_grd_to_db.xml`, `scripts/run_snap.py` | ESA SNAP graph from raw scene to calibrated, terrain-corrected image in dB |
| `src/sarflood/speckle.py` | Lee speckle filter |
| `src/sarflood/threshold.py` | Otsu threshold and a threshold tuned on training events |
| `src/sarflood/splits.py` | leave-one-event-out folds with a leakage check |
| `src/sarflood/models.py`, `train.py`, `data.py` | U-Net and TerraMind, one shared training loop |
| `src/sarflood/scene.py`, `sindh.py` | whole scenes in tiles, frozen settings |
| `src/sarflood/metrics.py`, `evaluation.py`, `area.py` | scores, bootstrap intervals, exact pixel areas |
| `scripts/` | one entry point per step; `data/README.md` lists them in order |
| `qgis/make_coverage_map.py` | QGIS print layout of the scenes and the study area |

The maths of each part is in `LEARNING.md`.

## 5. Tests and splits

- **Past floods:** the 446 hand-labelled Sentinel-1 chips of Sen1Floods11, 11 flood events. Each event is the test once, with training on the other 10. The dataset's official split is used only to compare with published numbers, because it puts chips of the same flood in training and test.
- **Sindh, 11 Sep 2022:** the final models and thresholds, trained on all 11 events, scored against the Kuro Siwo expert outlines. No Sindh 2022 data is used for training, tuning or model choice.
- **Sindh, 30 Aug 2022:** the same maps against the Copernicus EMS outlines of the Larkana area.
- **Comparison:** TU Wien's flood maps, made from the same satellite passes.

## 6. Checks set in advance and their outcome

| Check | Pass mark | Outcome |
| --- | --- | --- |
| No event in both training and test | a test fails if it happens | passes (`tests/test_splits.py`) |
| My Lee filter against SNAP's | median difference below 0.01 dB | below 0.000001 dB (`reports/speckle/lee_vs_snap.csv`) |
| Areas from pixels against an equal-area projection | within 0.1 % per district | within 0.013 % (`reports/sindh/area_check.csv`) |
| TU Wien's published score reproduced on the Larkana area | within 5 points of 80.2 % | 77.6 % on the pixels TU Wien maps (within the mark), 70.6 % with its masked pixels as no flood (outside it); the mark did not say which counts (`reports/sindh/cems_check.csv`) |
| SNAP images against Earth Engine images of the same date | difference in dB reported | **not done** |

## 7. What changed

- **Three dates instead of nine.** 26 May, 30 Aug and 11 Sep are mapped; the other six passes of the season are listed in `DATA_CARD.md` but were not processed.
- **No Earth Engine cross-check.** The training chips were processed by Earth Engine and the Sindh scenes by SNAP. The steps match on paper, but the values were not compared. This is the largest open question about the Sindh inputs.
- **The flood maps are drawn with matplotlib,** only the coverage map with QGIS (`DECISIONS.md` D13).
- **A small sample instead of an app:** `scripts/demo.py` runs in under a minute on a bundled 10 km block.

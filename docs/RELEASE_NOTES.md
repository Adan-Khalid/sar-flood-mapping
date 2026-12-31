# v1.0.0

First release: flood water mapped from Sentinel-1 radar with a tuned threshold, a U-Net and a fine-tuned pretrained model (TerraMind), scored on 11 past floods left out of training and on the 2022 flood in Sindh, Pakistan.

## What it does

- Turns raw Sentinel-1 scenes into calibrated, terrain-corrected images in dB with an ESA SNAP graph, all dates on one 10 m grid.
- Maps water with an Otsu threshold, a tuned threshold after a Lee filter, a U-Net and TerraMind, with settings and model hashes saved before the first map.
- Scores the maps against the Kuro Siwo expert outlines and the Copernicus EMS outlines, with block-bootstrap intervals, next to TU Wien's flood maps of the same satellite passes.
- Runs a demo on a bundled 10 km block in under a minute: `uv run python scripts/demo.py`.

## Key results

| Test (IoU) | Tuned threshold | U-Net | TerraMind | TU Wien |
| --- | --- | --- | --- | --- |
| Mean over 11 held-out floods | 0.505 | 0.579 | 0.568 | not tested |
| Sindh, 11 Sep 2022, all water | 0.669 | 0.699 | 0.708 | maps flood only |
| Sindh, 11 Sep 2022, flood only | 0.652 | 0.691 | 0.715 | 0.769 |
| Larkana area, 30 Aug 2022, flood only | 0.722 | 0.776 | 0.750 | 0.706 |

Sources: `reports/comparison/loeo_summary.csv`, `reports/sindh/scores.csv`, `tuwien_scores.csv`, `cems_scores.csv`.

## Known limits

Not an official flood map. Every method calls some dry, dark ground water, most clearly on the May image, and the threshold most of all. The two networks are not measurably different on all water; for flood only TerraMind is ahead by 0.024. The gain over the threshold comes from one of the two districts. TU Wien's score on 30 August counts its masked ground as no flood; on the ground it maps it scores 0.776, within the range of the methods here (0.749 to 0.794). One flood, three dates and one training run per model. The training data states no licence, so the trained weights are not shared. SNAP and Earth Engine images were not compared on the same scene.

# Decisions

One entry per decision: what was decided, why, and what was rejected. Newest last. The dates are the days the entries were written; the code was committed later, so the commit history does not prove the order.

## D1. Train on the hand-labelled Sentinel-1 chips only (15 Nov 2026)

- **Decision:** use the 446 hand-labelled chips of Sen1Floods11 (0.73 GB), not the 4,385 weakly labelled chips.
- **Why:** hand labels are the trusted target, they are enough for leave-one-event-out training, and the download is small.
- **Rejected for now:** the weakly labelled radar chips (7.3 GB). They can be added later as an experiment if the networks are short of data.

## D2. Leave one event out is the main test (15 Nov 2026)

- **Decision:** every method is scored on each of the 11 flood events in turn, trained on the other 10.
- **Why:** the official split puts chips from the same 10 events in training, validation and test (checked: `reports/data/official_split_by_event.csv`), so its test score says little about a new flood.
- **Kept as well:** the official split, only so results can be set next to published numbers.

## D3. Sindh track: Sentinel-1A relative orbit 78 (15 Nov 2026)

- **Decision:** use the descending orbit-78 scene that covers Larkana to Dadu, every 12 days from May to October 2022.
- **Why:** one scene covers the study area; Roth et al. (2023) report flooded area for the same orbit-78 dates; the Copernicus EMS Larkana map is from the same day as the 30 Aug pass; the Kuro Siwo Pakistan outlines (reference date 10 Sep) are most likely drawn on the 11 Sep pass.
- **Rejected:** relative orbit 42 (ascending). It covers Dadu and Manchar Lake in one scene, but no published per-date areas match its dates.

## D4. Sen1Floods11 licence (15 Nov 2026)

- **Decision:** research use only; the data is never redistributed (the repo holds download scripts); trained model weights are not published until the dataset authors confirm their terms.
- **Why:** the repository has no licence file and the bucket metadata says "proprietary".

## D5. Grid check tolerance (15 Nov 2026)

- **Decision:** radar and label rasters must line up to within 1e-9 degrees (about 0.1 mm).
- **Why:** an exact comparison failed on every chip because the pixel size differs by 6e-18 degrees between files, which is float rounding. A one-pixel shift is still caught (test in `tests/test_sen1floods11.py`).

## D6. Python 3.12 (15 Nov 2026)

- **Decision:** require Python 3.12 or newer, and pin 3.12 for this repo (`.python-version`).
- **Why:** rasterio 1.5 needs at least 3.12, and QGIS 3.44 ships Python 3.12. Without the pin, uv picked the newest Python on the laptop (3.14); the data checks gave identical results on both.

## D7. Lee filter in SNAP's form, not Kuan's (15 Nov 2026)

- **Decision:** weight `w = 1 - Cu^2 / Ci^2`, window mean where `Ci < Cu`, n - 1 sample variance, NaN ignored.
- **Why:** this is what SNAP's `Lee.java` computes (read in the ESA microwave toolbox source), and the Sindh scenes will be filtered in SNAP, so my filter must match it. The first draft of the plan had the Kuan weight, which divides by `1 + Cu^2`.
- **Check:** `tests/test_speckle.py::test_matches_snap_logic_pixel_by_pixel`.

## D8. ENL 4.4 (15 Nov 2026)

- **Decision:** use ENL 4.4 in the Lee filter.
- **Why:** it is ESA's value for IW GRD High Resolution (SentiWiki, "S1 products", Table 6), and the most common ENL over 958,091 dry-land windows of the training chips is 4.25 to 4.5 in VH and 4.5 to 4.75 in VV (`reports/speckle/enl_summary.csv`).

## D9. Pooled IoU per event (15 Nov 2026)

- **Decision:** add up TP, FP and FN over all pixels of an event, then compute IoU and F1; report every event, the mean over events and the worst event.
- **Why:** a per-chip mean is undefined on the 52 chips with no water and gives tiny chips the weight of large floods. The choice changes numbers a lot (0.718 pooled vs 0.474 per-chip mean for the same predictions on Bolivia), so it is stated next to every result.

## D10. Validation chips inside each fold (15 Nov 2026)

- **Decision:** 15 % of each training event's chips, fixed by seed 42, are the validation set for early stopping; the held-out event is never used.
- **Why:** keeps all 10 training events in training while still giving a validation set. Holding out a second whole event for validation was considered and deferred (it would remove another event from 446 chips).

## D11. First network: U-Net with an ImageNet ResNet-34 encoder (15 Nov 2026)

- **Decision:** segmentation_models_pytorch U-Net, ResNet-34 encoder with ImageNet weights, 2 input channels, whole 512 x 512 chips, BCE plus Dice on valid pixels, AdamW 3e-4 with a cosine schedule, early stopping on validation IoU (`configs/unet_resnet34.yaml`).
- **Why:** a standard, well-understood baseline network that trains quickly on a free GPU; pretrained filters help with only about 370 training chips per fold. TerraMind comes after, as the larger pretrained model.

## D12. Train on Kaggle from a code bundle (15 Nov 2026)

- **Decision:** upload a zip of the code (no data) as a private Kaggle dataset; the notebook downloads Sen1Floods11 from the public bucket itself.
- **Why:** the code was not on GitHub when the networks were trained, and the data is never redistributed (D4).

## D13. Maps are made in QGIS by script (15 Nov 2026)

- **Decision:** the coverage map is a QGIS print layout built and exported by a PyQGIS script in `qgis/`, and the `.qgz` project is saved next to it.
- **Why:** a print layout has a scale bar, north arrow, grid, inset and credits, can be opened and edited in QGIS, and can be rebuilt exactly.
- **Changed on 29 Dec 2026:** the first idea was to make every map this way. The flood maps are drawn with matplotlib instead, because they come straight from the scoring rasters; only the coverage map uses QGIS.

## D14. Final models for the Sindh scenes (16 Nov 2026)

- **Decision:** `--folds final` trains two models with the same settings as the held-out-event runs: one on all 11 events and one on all except Pakistan 2017. The validation chips are the same 15 % per event; there is no test set.
- **Why:** the Sindh 2022 scenes are the test. Training on everything gives the best model to apply; the second model checks whether the Pakistan 2017 chips (Punjab and north, not Sindh) change the Sindh result.

## D15. Getting results back from Kaggle (16 Nov 2026)

- **Decision:** download the result zip from the saved version's Output tab and unpack only `reports/unet/...` (into git) and `models/...` (kept out of git).
- **Why:** Kaggle's output browser lists only the first 500 files, and the run folder also held the 1,789 downloaded chips, so single result files were hidden. From now on the notebook writes a small reports zip and a separate models zip and deletes the chips at the end.

## D16. Lee-filter experiment for the network (16 Nov 2026)

- **Decision:** `configs/unet_resnet34_lee.yaml` filters every chip (7 x 7 Lee, ENL 4.4, linear intensity, back to dB) before normalisation, for training, validation and the held-out test alike; everything else is identical to `unet_resnet34.yaml`. The setting is stored in each saved model, and scripts that reuse a model apply the same filter.
- **Why:** the threshold half of the experiment showed Lee helps every threshold (D8, E5a). Changing only the input lets the comparison answer whether the network also gains, using the same folds and scoring.

## D17. Several Kaggle runs per session (16 Nov 2026)

- **Decision:** the notebook's `RUN` is a list, and each run's output folder is fixed in its `PLAN` table.
- **Why:** each Kaggle session spends a few minutes installing packages and downloading the chips; queuing the final models, the Lee experiment and extra seeds in one saved version costs one upload and one session.

## D18. No Lee filter in front of the U-Net (17 Nov 2026)

- **Decision:** the Sindh maps use the U-Net trained on unfiltered chips (the final models of D14). The Lee filter stays in the threshold baseline (tuned VH after a 7 x 7 Lee filter), which is the strongest threshold.
- **Why:** on the 11 held-out events the filter changed the U-Net's mean IoU by -0.006, with a bootstrap 95 % interval of -0.027 to +0.013, while it gave the threshold +0.041 (E5b, `reports/comparison/lee_effect.csv`). No measurable gain, one processing step fewer, and the final models were already trained without it.
- **Rejected:** retraining the final models with the filter. It would cost about 11 GPU minutes for no expected gain. Revisit only if the SNAP-processed Sindh scenes turn out much noisier than the training chips.

## D19. One model folder per run (17 Nov 2026)

- **Decision:** `scripts/train_unet.py` saves weights to `models/<run>/<fold>.pt`, where `<run>` is the name of the `--out` folder, so `models/<run>` always sits next to `reports/unet/<run>`. The existing files were moved to match (`unet_resnet34_loeo`, `unet_resnet34_official`, `unet_resnet34_official_seed2`, `unet_resnet34_final`, `unet_resnet34_lee_loeo`), after reading the seed stored inside each file.
- **Why:** weights used to go to `models/<config name>/`, so on Kaggle the seed-2 official run overwrote the seed-1 weights (same config). The seed-1 scores are complete in `reports/unet/unet_resnet34_official_seed1/`; only its weights are lost, and no later step needs them.
- **Rejected:** adding the seed to the file name. The run folder already names everything that differs between runs (config, folds, seed).

## D20. Sindh study area: Qambar Shahdadkot and Dadu districts (18 Nov 2026)

- **Decision:** the study area is the part of the Qambar Shahdadkot and Dadu districts (geoBoundaries ADM2) that lies inside all 16 orbit-78 scenes from May to October 2022 and inside the Kuro Siwo expert-outline area: 13,618.8 km² (`configs/study_area.geojson`, made by `scripts/make_study_area.py`). SNAP cuts the box around it (67.17 to 68.55 degrees east, 26.44 to 27.92 north); pixels outside the polygon are masked afterwards. All of Qambar Shahdadkot and 81.5 % of Dadu are inside (`reports/scenes/study_area_districts.csv`).
- **Why:** these right-bank districts hold Larkana, Dadu, Mehar, Johi and Khairpur Nathan Shah, where the 2022 flood was worst in this scene; every pixel has an image on every date and an expert label on 11 Sep. In geoBoundaries, Larkana city lies inside "Qambar Shahdadkot" (no separate Larkana district), so district totals use that boundary set's names.
- **Rejected:** the whole overlap of the scenes and the expert outlines (36,865 km², 15 districts, about 4 GB per date at 10 m): more desert and mountain than flood plain, and too much disk for nine dates. A hand-drawn box: no reason a reader could check.
- **Same grid for every date:** terrain correction aligns all outputs to one 10 m latitude-longitude grid (origin at 0, 0; `alignToStandardGrid` in `snap/s1_grd_to_db.xml`), so before and after images line up pixel for pixel without resampling.

## D21. Thresholds for Sindh tuned on all 11 events, frozen with the models (19 Nov 2026)

- **Decision:** the tuned VH thresholds used on Sindh are chosen like the final U-Net is trained: on the pooled water and dry histograms of all 446 hand-labelled chips (11 events, `reports/baselines/pooled_histograms.csv`): -23.2 dB for VH and -22.5 dB after the Lee filter. `scripts/map_sindh.py` writes them, the U-Net probability threshold (0.5) and the SHA-256 hash of both final model files to `reports/sindh/frozen_settings.json` before the first map, and refuses to run if any of them changes.
- **Why:** the Sindh scenes are the test. Nothing may be tuned or chosen after looking at them, and the hash shows that the models scored later are the ones trained before Sindh was seen. Both thresholds sit inside the range the held-out folds chose (VH -23.5 to -22.9 dB, Lee VH -22.8 to -22.2 dB, `reports/baselines/thresholds.csv`), so pooling all events changes little.
- **Rejected:** the threshold of one held-out fold (arbitrary which one); the mean of the 11 fold thresholds (not the threshold any rule would pick); Otsu alone (it is kept, but as the label-free baseline, because it fails when a scene has little water).

## D22. Whole scenes in tiles with a margin; flood as change against 26 May (19 Nov 2026)

- **Decision:** the network runs on 1,024 x 1,024 tiles read with 64 extra pixels on every side, and only the core is kept (`src/sarflood/scene.py`). Each map also gets "new water": water on the date on ground that the same method called dry on 26 May, before the monsoon.
- **Why:** one full-resolution feature map of the network would need 16.2 GB here, more than the laptop's memory; the margin keeps edge effects out of the map at 1.27 times the cost, and every pixel is mapped once. The change rule removes permanent water and ground that a method calls water on every date (smooth dry soil), which a single image cannot tell apart from flood.
- **Rejected:** averaging overlapping tiles (2 to 4 times the cost, and a blended probability is no longer one model output); tiles without a margin (pixels at tile edges would see less of their surroundings); a permanent-water layer instead of 26 May (kept as a later check, because it does not remove ground that is wrongly called water on every date).

## D23. How the Sindh maps are scored against the expert outlines (19 Nov 2026)

- **Decision:** the Kuro Siwo outlines are rasterised on the 10 m grid of the SNAP images (a pixel belongs to a polygon if its centre is inside; permanent water wins where the flood and permanent-water layers overlap, which does not happen in the study area). Three scores per method: all water (the training target), flood only (permanent-water pixels left out) and new water against 26 May (flood only). Confusion areas are in km² on the ellipsoid and pooled over the study area. Intervals come from resampling the 180 blocks of 1,024 x 1,024 pixels (about 10 km) with replacement, 10,000 draws, seed 0; every method uses the same draws, so differences against the Lee threshold are paired (`scripts/score_sindh.py`, `sarflood.evaluation.bootstrap_pooled_iou`).
- **Why:** pixel-level resampling would treat about 150 million correlated pixels (13,590 km² at about 88.6 m² each) as independent and give intervals that are far too narrow; blocks keep neighbouring pixels together. The three scores separate what the training target measures (all water) from what flood mapping needs (flood only) and from the change rule (D22).
- **Rejected:** scoring by pixel count without area weights (the study area spans 1.5 degrees of latitude, so pixel areas differ by 1.3 % from north to south); larger blocks (fewer than 50 blocks would make the intervals unstable). The outlines' date is not in the files, so every date is scored against them, and the date with the best fit is reported as a check, not as a fact.
- **Limits:** floods are correlated over more than 10 km, so the intervals are probably too narrow; one flood, one image, one model per method.

## D24. TerraMind trained with the same loop as the U-Net (19 Nov 2026)

- **Decision:** TerraMind 1.0 base (Apache-2.0) is built with TerraTorch 1.2.14 on Sentinel-1 GRD only (`sarflood.models.TerraMindSegmenter`), with the neck and U-Net decoder of the published Sen1Floods11 recipe (layers 2, 5, 8, 11; decoder channels 512, 256, 128, 64; head dropout 0.1), its learning rate (2e-5, AdamW with the default weight decay 0.01) and its own pretraining standardisation of VV and VH in dB (means -12.599 and -20.293, standard deviations 5.195 and 5.890). Everything else is shared with the U-Net through `scripts/train_unet.py`: chips, leave-one-event-out folds and validation chips, D4 augmentation (8 orientations), BCE + Dice on valid pixels, cosine schedule over 60 epochs, early stopping on validation IoU after 10 epochs without gain, threshold 0.5, clipping to -50 to +10 dB, missing pixels set to the standardised mean, and the scoring code. The model outputs one water logit, like the U-Net.
- **Why:** the research question is whether the pretrained model beats the U-Net on floods it never saw, so only the network and the settings its authors recommend for it may differ. Using TerraTorch for the model alone, not its Lightning training task, keeps the loop, loss and model selection identical. The pretraining standardisation is what the pretrained weights expect; the U-Net keeps statistics fitted on each fold's training chips, as before.
- **Rejected:** the published recipe as is (two-class Dice loss without masking missing radar values, replacing missing values by 0 dB, which is brighter than almost all land after standardisation, and no early stopping): it would change three things at once. TerraMind large (an encoder about 3.5 times larger) and tiny: base is the size the paper reports for Sentinel-1 on Sen1Floods11 (water IoU 68.00 on the official split, `RESEARCH_LOG.md` row 6), which `"tm_official"` checks first.
- **Practical:** TerraTorch sits in its own dependency group (`uv sync --group terramind`), so CI and the U-Net work do not install it; the TerraMind test is skipped without it. Only the two final TerraMind models are kept (about 400 MB each).

## D25. Sindh maps in sets, each frozen on its own (20 Nov 2026)

- **Decision:** the Sindh water maps come in sets (`sarflood.sindh.MAP_SETS`): "main" (the thresholds and both U-Nets, frozen on 19 Nov in `reports/sindh/frozen_settings.json`) and "terramind" (both TerraMind models, frozen on 20 Nov in `reports/sindh/frozen_settings_terramind.json` before its first map). Each set has its own map files; `scripts/map_sindh.py --set terramind` adds a set without touching the files or settings of the main set, and the area and scoring scripts read every set that covers all dates.
- **Why:** the TerraMind models were trained after the main maps had been scored against the expert outlines. Adding them to the main set would have changed its frozen settings file; a separate set keeps the record of what was fixed when. The TerraMind models themselves never saw Sindh data or the outlines, so their test stays clean. Re-running the main set after the change reproduced its area tables byte for byte.
- **Rejected:** rewriting the main frozen settings with the new models added (the hash check would then no longer show what was fixed before the 19 Nov scores).

## D26. TerraMind paired with the U-Net in the Sindh scores (22 Nov 2026)

- **Decision:** besides every method against the Lee threshold, `scripts/score_sindh.py` now also writes each TerraMind model minus the U-Net trained on the same chips (all 11 events, and without Pakistan 2017) to `reports/sindh/score_differences.csv`, using the same bootstrap draws, so the difference is paired.
- **Why:** the main question is TerraMind against the U-Net, and their separate intervals overlap; a paired difference removes the block-to-block variation both share and is the right test. Added after the separate TerraMind scores were seen, which is stated wherever it is quoted. The rows of every earlier comparison came out identical (checked against a copy of the files from before the change).
- **Rejected:** comparing the two separate intervals (overlap does not mean no difference when both methods vary together from block to block).

## D27. Pass mark for my Lee filter against SNAP's, fixed before comparing (22 Nov 2026)

- **Decision:** both filters run on the same 2,048 x 2,048 pixel subset of the 30 Aug VH image in linear power (7 x 7 window, ENL 4.4, SNAP's ENL estimate switched off). The comparison is in dB on pixels at least 3 pixels from the subset edge and from any missing pixel, where both filters see a full window. Pass: median absolute difference below 0.01 dB and 99th percentile below 0.1 dB. All valid pixels are reported too, without a pass mark, because the two programs may treat image edges and missing pixels differently.
- **Why:** my filter is written to follow SNAP's formula (`RESEARCH_LOG.md` row 24b) and a unit test already matches a pixel-by-pixel copy of that formula, so any real difference can only come from SNAP doing something its source does not show (another variance estimate, rounding, edge rules). 0.01 dB is far below anything that could move a threshold decision (the tuned thresholds are given to 0.1 dB).
- **Rejected:** a whole scene (SNAP would need minutes and gigabytes for no extra information); comparing in linear units only (dB is what the thresholds use).

## D28. How the 30 Aug maps are scored against the Copernicus EMS outlines (22 Nov 2026)

- **Decision:** flood-only IoU inside the Larkana area of interest of EMSR629 (963.5 km²).
  - Flood is the layer `observedEventA` (9,690 polygons, drawn semi-automatically on SPOT-6/7 images of 30 Aug 2022, 05:44 UTC). Permanent water is left out: `hydrographyA` classes BH080 (lake) and BH140 (river), plus the Kuro Siwo permanent-water layer. BH090 ("land subject to inundation") is land that floods, so it is scored like any land. Pixels in `imageFootprintA` marked "Not Analysed" (1.7 km²) are left out.
  - Polygons are rasterised on the 10 m grid by pixel centre, as for Kuro Siwo (D23). TU Wien's masked pixels count as "no flood", and a second version scores only the pixels TU Wien maps.
  - Blocks of 256 pixels (about 2.5 km) for the intervals, because the area holds only about 12 blocks of 1,024 pixels; 512-pixel blocks as a check. Floods are correlated over more than 2.5 km, so these intervals are narrower than they should be.
  - TU Wien's critical success index is computed first and compared with the published 80.2 % (Roth et al. 2023, Table 2). It counts as reproduced within 5 points; Roth et al. scored on their own 20 m grid, so an exact match is not expected.
- **Why:** a second reference, made by other people from another sensor, shows how much the ranking of the methods depends on the reference and the date.
- **Added after the scores were seen:** the same pixels are also scored against the Kuro Siwo outlines, for 30 Aug and 11 Sep (`EXPERIMENTS.md` C6), because the first result had two possible causes.
- **Limits:** another date and a smaller area than the 11 Sep test; the product also used a Sentinel-2 image from before the flood (1 Aug 2022).

## D29. The bundled sample and what the visuals show (29 Dec 2026)

- **Decision:** the repository carries one 1,024 x 1,024 pixel block of the 11 Sep scene (radar image, three water maps, expert outlines; 3.6 MB) so that `scripts/demo.py` runs without any download. `scripts/make_sample.py` picks the block by rule: inside the study area, at least 10 % outlined water, and scores closest to those of the whole study area for the three methods.
- **Why:** the full scenes are 1.7 GB each and the network weights are not shared (D4). A rule keeps the block typical instead of flattering.
- **The map in the hero figure, animation and preview image is TerraMind's.** It calls the least dry ground water of the two networks. Its lead over the U-Net on all water is not measurable (D26), and the README says so next to the number.

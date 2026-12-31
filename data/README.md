# Data

Apart from the small sample in [`sample/`](sample/README.md), no data is stored in this repository. Sources, sizes, licences and citations are in [docs/DATA_CARD.md](../docs/DATA_CARD.md). Downloaded files go in `data/raw/`, intermediate files in `data/interim/` and processed files in `data/processed/`; all three folders are ignored by git.

The steps below rebuild every table and figure, in order. The trained networks are not shared ([docs/DATA_CARD.md](../docs/DATA_CARD.md), section 12), so the network maps need the training runs of [docs/RUN_ON_KAGGLE.md](../docs/RUN_ON_KAGGLE.md) first; the thresholds do not.

## Sen1Floods11, hand-labelled Sentinel-1 chips (0.73 GB)

No account is needed: the bucket is public and files come over plain HTTPS.

```powershell
uv run python -I scripts/download_sen1floods11.py --out data/raw/sen1floods11
uv run python -I scripts/check_sen1floods11.py --root data/raw/sen1floods11
```

The first command downloads 1,789 files (446 chips x 4 layers, the 4 official split files and the event metadata) and checks each one against the size and MD5 hash the bucket reports. Running it again skips files that are already complete. The list of files with their hashes is written to `reports/data/sen1floods11_manifest.csv`.

The second command checks the chips (count, shape, coordinate system, label values, radar and label grids line up) and writes per-chip and per-event summaries to `reports/data/`.

Layout after download:

```
data/raw/sen1floods11/v1.1/
  Sen1Floods11_Metadata.geojson
  data/flood_events/HandLabeled/S1Hand/            <event>_<id>_S1Hand.tif     (VV, VH in dB)
  data/flood_events/HandLabeled/LabelHand/         <event>_<id>_LabelHand.tif  (-1, 0, 1)
  data/flood_events/HandLabeled/JRCWaterHand/      permanent water
  data/flood_events/HandLabeled/S1OtsuLabelHand/   the dataset authors' Otsu labels
  splits/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv
```

## Thresholds on the past floods

```powershell
uv run python -I scripts/measure_enl.py
uv run python -I scripts/evaluate_thresholds.py
uv run python -I scripts/plot_baselines.py
uv run python -I scripts/plot_lee_check.py
uv run python -I scripts/plot_example_chips.py
```

The first measures the speckle level that sets the Lee filter (`reports/speckle/`). The second tunes and scores every threshold with each flood left out in turn (`reports/baselines/`). The other three draw figures. Those of `plot_lee_check.py` and `plot_example_chips.py` show training images, so git ignores them.

## Networks on the past floods

Train them first, as described in [docs/RUN_ON_KAGGLE.md](../docs/RUN_ON_KAGGLE.md), and unzip the results into the repository. Then:

```powershell
uv run python -I scripts/compare_methods.py --runs reports/terramind/terramind_v1_base_loeo reports/unet/unet_resnet34_loeo
uv run python -I scripts/compare_lee.py
uv run python -I scripts/compare_official.py
uv run python -I scripts/plot_failure_cases.py
```

These write the comparison tables in `reports/comparison/` (all methods, the effect of the Lee filter, the official split) and the figures `loeo_iou_per_event.png`, `lee_effect.png` and `unet_failure_cases.png` (git ignores the last one, because it shows training images).

## Map layers and town locations (about 3.4 MB)

```powershell
uv run python -I scripts/download_basemap.py
```

Downloads province and district boundaries (geoBoundaries), rivers (Natural Earth) and the outline of the Kuro Siwo Pakistan 2022 labelled area into `data/raw/basemap/` and `data/raw/kurosiwo/aoi/`, and writes their SHA-256 hashes to `reports/data/basemap_manifest.csv`. The town locations are already in `configs/places_sindh.csv` (made once with `scripts/geocode_places.py`).

## Sentinel-1 scenes over Sindh, 2022

Finding scenes needs no account:

```powershell
uv run python -I scripts/search_scenes.py
```

This writes the scene list and outlines to `reports/scenes/`. Downloading the scenes themselves needs a free Copernicus Data Space account (credentials in `.env`, see `.env.example`):

```powershell
# log in and list the scenes with size and MD5, without downloading
uv run python -I scripts/fetch_scenes.py --dates 2022-05-26 2022-08-30 2022-09-11 --check
# download (1.72 GB each); each file is checked against the catalogue's size and MD5
uv run python -I scripts/fetch_scenes.py --dates 2022-05-26 2022-08-30 2022-09-11
```

Scenes are saved as `data/raw/sentinel1/<product name>.zip`. A file stays `.zip.part` until its size and MD5 match the catalogue.

## Study area and SNAP processing

```powershell
uv run python -I scripts/make_study_area.py
uv run python -I scripts/run_snap.py --dates 2022-05-26 2022-08-30 2022-09-11
uv run python -I scripts/check_sindh_stack.py --dates 2022-05-26 2022-08-30 2022-09-11
```

The first writes the study-area polygon to `configs/study_area.geojson` (already in the repository). The second runs `snap/s1_grd_to_db.xml` with SNAP's `gpt` on each scene and writes `data/interim/sentinel1/<date>_sigma0_db.tif` (band 1 VH, band 2 VV, in dB, 10 m, WGS84, no-data 0), with a check report per date in `reports/snap/`. Set `SNAP_GPT` to the full path of `gpt` if it is not on the PATH or in the usual install folder. On the first run SNAP also downloads the precise orbit files and the SRTM 1 arc-second elevation tiles it needs; each scene then takes about 40 minutes on a laptop. If an output already exists, the script only checks it (use `--force` to process again). The third checks that all dates share one pixel grid and writes `reports/snap/stack_check.csv` and `reports/figures/sindh_vh_by_date.png` (about 2 minutes).

## Water maps for Sindh

Needs the SNAP outputs above, the final models in `models/unet_resnet34_final/` (made by `scripts/train_unet.py --folds final`, see `docs/RUN_ON_KAGGLE.md`) and the geoBoundaries file from `scripts/download_basemap.py`.

```powershell
uv run python -I scripts/map_sindh.py --dates 2022-05-26 2022-08-30 2022-09-11
uv run python -I scripts/plot_sindh_maps.py --dates 2022-05-26 2022-08-30 2022-09-11
```

The first writes `reports/sindh/frozen_settings.json` on its first run (and stops on later runs if a threshold or model file has changed), then one water map and one U-Net probability map per date in `data/processed/sindh/` (about 25 to 45 minutes per date on a laptop CPU), and the tables `reports/sindh/water_km2.csv` and `new_water_km2.csv`. The second draws `reports/figures/sindh_water_maps.png` and `sindh_water_km2.png`.

The TerraMind maps are a separate set with their own frozen settings file (`reports/sindh/frozen_settings_terramind.json`). They need the TerraTorch group and the two models in `models/terramind_v1_base_final/`:

```powershell
uv sync --group terramind
uv run --group terramind python -I scripts/map_sindh.py --set terramind --dates 2022-05-26 2022-08-30 2022-09-11
```

This writes `<date>_water_terramind.tif` and `<date>_terramind_probability.tif` per date and adds the TerraMind rows to both area tables. It is slow on a CPU: about 1.7 to 2.1 hours per date on the laptop. A date is skipped once its run report exists, so an interrupted run can simply be started again.

Disk space: the three processed scenes take 6.6 GB, the maps about 0.9 GB and the model files 3.5 GB, on top of the 5.2 GB of raw scenes.

## Expert outlines and the Sindh test

```powershell
uv run python -I scripts/download_kurosiwo.py
uv run python -I scripts/score_sindh.py --dates 2022-05-26 2022-08-30 2022-09-11
uv run python -I scripts/plot_sindh_scores.py
```

The first downloads the Kuro Siwo flood and permanent-water outlines for Pakistan 2022 (about 81 MB, MIT licence) from a fixed commit into `data/raw/kurosiwo/`, checks each file's size and writes SHA-256 hashes to `reports/data/kurosiwo_manifest.csv`. The second turns them into `data/processed/sindh/kurosiwo_labels.tif` and writes `reports/sindh/labels_summary.json`, `scores.csv`, `score_differences.csv` and `label_crosstab.csv` (about 7 minutes). The third draws `reports/figures/sindh_agreement_11sep.png` and `sindh_scores.png`. The outlines are used only for testing. Once the TerraMind maps exist, the scores include them, paired with the U-Net trained on the same chips.

## Checks of the Sindh results

```powershell
uv run python -I scripts/check_tile_seams.py --dates 2022-05-26 2022-08-30 2022-09-11
uv run --group terramind python -I scripts/check_tiling.py
uv run python -I scripts/check_lee_vs_snap.py
uv run python -I scripts/check_areas.py
uv run python -I scripts/plot_sindh_failures.py
```

In order: seams along the tile borders of every map (`reports/sindh/tile_seams.csv`, about 2 minutes); TerraMind on 11 Sep again on a grid shifted by half a tile, scored as the frozen map (`tiling_check.csv`, about an hour on a laptop CPU); my Lee filter against SNAP's on a 2,048-pixel subset (`reports/speckle/lee_vs_snap.csv`, needs SNAP's `gpt`); district areas three ways (`area_check.csv`); and the failure-case figure (`reports/figures/sindh_failure_cases.png`).

## TU Wien flood maps (347.5 MiB, CC BY 4.0)

```powershell
uv run python -I scripts/download_tuwien.py
uv run python -I scripts/compare_tuwien.py
uv run python -I scripts/plot_tuwien.py
```

The first downloads `FLOOD-HM-MASKED.zip` from the TU Wien research data repository, checks its size and MD5 against the repository and unpacks it into `data/raw/tuwien/`. The second puts the 30 Aug and 11 Sep maps of the same orbit-78 acquisitions on the 10 m grid (`data/processed/sindh/<date>_tuwien_flood.tif`), scores them against the expert outlines next to my methods and compares flooded areas (`reports/sindh/tuwien_scores.csv`, `tuwien_differences.csv`, `tuwien_areas.csv`). The third draws `reports/figures/sindh_tuwien.png`.

## Copernicus EMS flood outlines for Larkana (28.2 MiB)

```powershell
uv run python -I scripts/download_cems.py
uv run python -I scripts/compare_cems.py --check-only
uv run python -I scripts/compare_cems.py
```

The first downloads the EMSR629 AOI01 delineation (drawn on SPOT-6/7 images of 30 Aug 2022), checks its size against the server, records its SHA-256 in `reports/data/cems_manifest.csv` and unpacks it into `data/raw/cems/`. The second checks the scoring code by computing TU Wien's score against these outlines, which has been published. The third scores every 30 Aug map against the outlines and, as a control, scores the same pixels against the Kuro Siwo outlines (`reports/sindh/cems_*.csv`). It needs the TU Wien step above first.

## Coverage map (QGIS)

Run with QGIS's own Python, from the repository root:

```powershell
& "C:\Program Files\QGIS 3.44.15\bin\python-qgis-ltr.bat" qgis/make_coverage_map.py
```

It writes `reports/figures/scene_coverage_map.png` and the QGIS project `qgis/sindh_coverage.qgz`, which opens in QGIS for editing.

## Sample, hero figure, animation and preview image

```powershell
uv run python -I scripts/make_sample.py
uv run python -I scripts/make_visuals.py
```

The first cuts the block in `data/sample/` from the 11 Sep scene, the maps and the outlines. The second draws `assets/hero.png`, `assets/demo.gif` and `assets/social-preview.png`. Both need all the steps above.

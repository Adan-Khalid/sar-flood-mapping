# Mapping the 2022 Sindh flood from Sentinel-1 radar

**A radar threshold, a U-Net and a pretrained satellite model (TerraMind), tested on 11 past floods and then on the 2022 flood in Sindh, Pakistan. Against outlines drawn by experts, the best map here reaches an overlap (IoU) of 0.71, against 0.67 for the threshold. For the flood alone, TU Wien's published maps, made with a method that knows what each pixel normally looks like, still do better: 0.77 against 0.71.**

![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/Adan-Khalid/sar-flood-mapping/actions/workflows/ci.yml/badge.svg)
![Radar](https://img.shields.io/badge/radar-Sentinel--1-lightgrey)

<p align="center">
  <img src="assets/demo.gif" alt="Animation of the radar image around Larkana and Khairpur Nathan Shah on 26 May, 30 August and 11 September 2022. Mapped water appears in blue on each date: a river and some dark ground in May, most of the plain in August, less in September. The last frame compares the September map with the expert outlines: blue where both show water, orange where only the map does, yellow where the map misses it." width="860">
</p>
<p align="center"><em>The same ground before and during the flood, then the check against the expert outlines. Blue is water mapped by TerraMind from the radar image alone (<code>scripts/make_visuals.py</code>). Contains modified Copernicus Sentinel data 2022. Outlines: Kuro Siwo. Towns: © OpenStreetMap contributors.</em></p>

## In plain words

During a flood the sky is full of cloud, so ordinary satellite photos show nothing. A radar satellite sends its own signal and sees through cloud, day and night. Calm water reflects that signal away, so flooded land looks dark in the image. The trouble is that dry, smooth ground looks dark too, and Sindh has a lot of it.

I took raw Sentinel-1 radar scenes of Sindh from before and during the 2022 flood, processed them with ESA's radar software, and mapped the water in three ways: a simple brightness limit, a neural network trained on 11 other floods, and a large pretrained satellite model adapted to the same task. Then I checked the maps against flood outlines drawn by experts, against a second set of outlines made from optical photos, and against flood maps published by TU Wien, whose method is also used in Europe's flood monitoring service.

## Results at a glance

IoU is the overlap between a map and the reference: 1 is a perfect match, 0 is none.

| Test | Tuned threshold | U-Net | TerraMind | TU Wien | Source |
| --- | --- | --- | --- | --- | --- |
| 11 past floods, each left out of training in turn: mean IoU (worst flood) | 0.505 (0.150) | **0.579** (0.238) | 0.568 (0.356) | not tested | `reports/comparison/loeo_summary.csv` |
| Sindh, 11 Sep 2022, all water | 0.669 (Otsu: 0.672) | 0.699 | **0.708** | maps flood only | `reports/sindh/scores.csv` |
| Sindh, 11 Sep 2022, flood only | 0.652 (Otsu: 0.679) | 0.691 | 0.715 | **0.769** | `reports/sindh/tuwien_scores.csv`, `scores.csv` |
| Larkana area, 30 Aug 2022, flood only, other outlines | 0.722 | **0.776** | 0.750 | 0.706 | `reports/sindh/cems_scores.csv` |
| 26 May, before the flood: ground called water that the experts mark dry even in September (share of the rivers and lakes found) | 2,665 km² (83 %) | 1,686 km² (69 %) | 831 km² (27 %) | not tested | `reports/sindh/label_crosstab.csv` |

How to read it:

- **The two networks are about equal, except for the flood alone.** On the past floods the U-Net is slightly ahead and on all water in Sindh TerraMind is, but both differences are within the uncertainty (TerraMind minus U-Net: -0.011, interval -0.047 to +0.032; +0.009, interval -0.004 to +0.022). For flood only in Sindh, TerraMind is ahead by 0.024 (0.012 to 0.038).
- **TerraMind is the cautious one.** The pictures show it because it puts less water on dry ground than the U-Net. In May that caution also costs it real water: it finds only 27 % of the rivers and lakes, and 67 % of the water it does map that day is on ground marked dry, against about 55 % for the other two.
- **TU Wien is better on 11 September,** by 0.054 (interval 0.032 to 0.077) over TerraMind for flood only. On 30 August around Larkana the order turns round. Part of that is TU Wien's mask: ground it gives no answer for counts as no flood. On the ground it does map it scores 0.776, within the range of my methods (0.749 to 0.794). The rest may come from the reference: scored against the Kuro Siwo outlines, TU Wien is first on the same ground on both dates (`reports/sindh/cems_aoi_kurosiwo_scores.csv`), but those outlines fit the September image, so this does not settle it.
- **The gain over the threshold comes from one district.** In Dadu the networks lead clearly (0.714 and 0.763 against 0.618, all water). In Qambar Shahdadkot, the larger district, the threshold is ahead (0.705 against 0.690 and 0.677).
- **It also depends on 28 labelled images from Pakistan.** They show another flood (2017, further north). Without them the U-Net scores 0.667 and TerraMind 0.677 on all water, no measurable gain over 0.669.

## The problem

A response team needs to know where the water is and how much ground it covers, within hours of a satellite pass and under cloud. Radar gives the image, but turning "dark" into "flooded" goes wrong in known ways: speckle makes single pixels noisy, dry flat ground and roads are dark, flooded crops and towns can be bright, and rivers and lakes are water but not flood. A model trained on floods in some countries may also fail in the next one. So the test that matters is on a flood the model was not trained on.

## Approach

```mermaid
flowchart TB
    subgraph past [11 past floods]
        direction LR
        A[Sen1Floods11<br/>446 labelled radar images] --> B[Tuned threshold<br/>after Lee filter]
        A --> C[U-Net<br/>ResNet-34 encoder]
        A --> D[TerraMind<br/>fine-tuned]
        B --> E[Leave one flood out:<br/>IoU per flood]
        C --> E
        D --> E
    end
    subgraph sindh [Sindh 2022]
        direction LR
        F[Raw Sentinel-1 scenes<br/>26 May, 30 Aug, 11 Sep] --> G[ESA SNAP:<br/>orbit, noise, calibration,<br/>terrain correction, dB]
        G --> H[Water maps<br/>in tiles, 10 m]
        H --> I[Kuro Siwo<br/>expert outlines]
        H --> J[Copernicus EMS<br/>optical outlines]
        H --> K[TU Wien<br/>flood maps]
    end
    past -->|the three methods, settings saved and hashed| sindh
```

Every method sees one radar image and answers one question per pixel: water or not. The threshold is a single number in decibels, applied after a Lee filter that smooths speckle. The U-Net looks at the neighbourhood of each pixel. TerraMind is a transformer pretrained by its authors on several kinds of satellite image, fine-tuned here with the same data, training loop and scoring as the U-Net. No Sindh 2022 image or outline was used for training or tuning. The maths and design choices are in [docs/LEARNING.md](docs/LEARNING.md).

## What I did

**1. Tested on floods left out of training.** The dataset's official split puts images of the same flood in training and test, which makes the U-Net look 0.020 to 0.030 better than it is on a new flood (`reports/comparison/official_seeds.csv`, `official_vs_held_out.csv`). So each of the 11 floods was the test once, with training on the other 10. The U-Net beats the threshold on 9 of 11. Every method is weakest on the two dry regions, Pakistan 2017 and Somalia 2018; TerraMind is the least weak there.

<p align="center"><img src="reports/figures/loeo_iou_per_event.png" alt="Dot chart of water IoU for five methods on each of 11 held-out floods. Cambodia is easiest at about 0.76 to 0.83; Somalia and Pakistan are hardest, with thresholds at 0.12 to 0.21, the U-Net at 0.24 to 0.27 and TerraMind at 0.36 to 0.39." width="720"></p>
<p align="center"><em>IoU on each held-out flood. Dotted lines are the means.</em></p>

**2. Wrote the classic parts myself and checked them.** Otsu threshold, tuned threshold, Lee filter and exact pixel areas on the ellipsoid. My Lee filter matches SNAP's to below 0.000001 dB on a 2,048-pixel square (`reports/speckle/lee_vs_snap.csv`), and district areas agree with an equal-area projection within 0.013 % (`reports/sindh/area_check.csv`). The filter helps the threshold (+0.041 mean IoU) but not the U-Net (-0.006, interval -0.027 to +0.013; `reports/comparison/lee_effect.csv`).

**3. Processed raw Sentinel-1 scenes with ESA SNAP.** Three scenes of 1.7 GB each, all put on one 10 m grid, so the dates share pixels exactly ([snap/s1_grd_to_db.xml](snap/s1_grd_to_db.xml), `reports/snap/stack_check.csv`).

**4. Mapped a study area of 13,619 km² in Sindh on three dates.** The scripts save the thresholds and a hash of each model file before the first map and stop if anything changes later (`reports/sindh/frozen_settings.json`).

<p align="center"><img src="assets/hero.png" alt="Two radar images of the study area side by side with mapped water in blue. On 26 May 2022 there is a patch of blue in the west and the Indus in the east, 1,236 square kilometres in all. On 30 August 2022 blue covers most of the plain between Larkana and Dadu, 7,088 square kilometres." width="860"></p>
<p align="center"><em>TerraMind's maps before and during the flood. In May, 67 % of what it calls water is ground the experts mark dry in September. The straight edges near Dadu are tile borders, a known fault of this map. Contains modified Copernicus Sentinel data 2022. Towns: © OpenStreetMap contributors.</em></p>

**5. Scored the maps against two references, next to TU Wien's published maps.** TU Wien compares each pixel with its own past and leaves out ground where floods cannot be seen, about a third of this area. On the 64 % it does map, it reaches 0.846 on 11 September against 0.741 to 0.747 for my three methods.

<p align="center"><img src="reports/figures/sindh_tuwien.png" alt="Three maps of the study area on 11 September 2022 for TU Wien, TerraMind and the U-Net, coloured by agreement with the expert outlines, and a chart of flood-only IoU: TU Wien 0.769, TerraMind 0.715, U-Net 0.691, threshold 0.652." width="860"></p>
<p align="center"><em>Orange is mapped flood that the experts mark dry. Grey is ground TU Wien gives no answer for. Of the false water, 44 % of the threshold's, 30 % of the U-Net's and 22 % of TerraMind's lies there, so most of the networks' errors are elsewhere.</em></p>

**6. Looked at the failures.** The windows below were picked by rule (the largest area of each kind of error), not by eye. In the last row, 96.5 % of the dry ground that every method calls water was already dark in May (`reports/sindh/failure_cases.csv`). The experts drew with earlier images beside the flood image; my methods see only one.

<p align="center"><img src="reports/figures/sindh_failure_cases.png" alt="Four rows of 5 km windows with the radar image, the expert outlines and three maps. Row A: dry ground called water in May, almost everywhere by the U-Net and in part by TerraMind. Row B: flooded field strips that TerraMind misses. Row C: a lake every method mostly misses. Row D: dark dry ground every method calls water." width="720"></p>
<p align="center"><em>Where the maps go wrong, on 26 May (A) and 11 September (B to D).</em></p>

## Results

**Sindh, 11 September 2022, against the Kuro Siwo expert outlines.** Study area 13,619 km². Models trained on all 11 past floods, one training run each. Intervals are 95 %, from resampling 10 km blocks.

| Method | IoU, all water | Precision | Recall | IoU, flood only |
| --- | --- | --- | --- | --- |
| Otsu threshold on the scene, after Lee filter | 0.672 (0.637 to 0.702) | 0.817 | 0.791 | 0.679 (0.650 to 0.705) |
| Tuned threshold, -23.2 dB | 0.637 (0.597 to 0.672) | 0.704 | 0.870 | 0.617 (0.574 to 0.654) |
| Tuned threshold after Lee filter, -22.5 dB | 0.669 (0.631 to 0.703) | 0.728 | 0.892 | 0.652 (0.610 to 0.688) |
| U-Net | 0.699 (0.666 to 0.728) | 0.732 | 0.939 | 0.691 (0.661 to 0.718) |
| U-Net, trained without Pakistan 2017 | 0.667 (0.631 to 0.699) | 0.690 | 0.952 | 0.645 (0.609 to 0.678) |
| TerraMind | 0.708 (0.670 to 0.741) | 0.772 | 0.895 | 0.715 (0.685 to 0.742) |
| TerraMind, trained without Pakistan 2017 | 0.677 (0.639 to 0.711) | 0.714 | 0.928 | 0.671 (0.637 to 0.702) |
| TU Wien (masked pixels count as no flood) | maps flood only | | | 0.769 (0.742 to 0.792) |

Source: `reports/sindh/scores.csv`, `tuwien_scores.csv`. A plain Otsu threshold, which needs no training at all, is as good as the tuned one here for all water and better for the flood alone (+0.027, interval 0.013 to 0.043), although it was worse on the past floods (0.428 against 0.505). Precision and recall are for all water.

**Water mapped in the study area, km²** (`reports/sindh/water_km2.csv`; rivers and lakes included):

| Method | 26 May | 30 Aug | 11 Sep |
| --- | --- | --- | --- |
| Tuned threshold after Lee filter | 4,893 | 6,634 | 5,664 |
| U-Net | 3,081 | 7,221 | 5,936 |
| TerraMind | 1,236 | 7,088 | 5,364 |
| Expert outlines (flood and permanent water) | | | 4,626 |

On 11 September all three methods map more water than the experts outlined. The configuration, seed and output file of every run are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and git. The demo uses a 10 km block of the 11 September scene that comes with the repository, so there is nothing else to download.

```bash
git clone https://github.com/Adan-Khalid/sar-flood-mapping.git
cd sar-flood-mapping
uv sync
uv run python scripts/demo.py
uv run pytest
```

The demo filters the radar image, applies the threshold, compares the result with the stored network maps and the expert outlines, prints the scores and saves this figure:

<p align="center"><img src="reports/demo/sindh_sample.png" alt="Four panels of a 10 km block: the radar image, then the threshold, U-Net and TerraMind maps coloured by agreement with the expert outlines, with IoU 0.69, 0.71 and 0.71." width="860"></p>
<p align="center"><em>One block is an example, not the result. It was picked by rule to score like the whole study area.</em></p>

Rebuilding everything takes about 6.4 GB of data (5.2 GB of it the raw scenes), 1.5 GB of pretrained weights, ESA SNAP and GPU training; the steps are in [data/README.md](data/README.md) and [docs/RUN_ON_KAGGLE.md](docs/RUN_ON_KAGGLE.md).

## Data

| Data | Used for | Licence |
| --- | --- | --- |
| [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), 446 hand-labelled Sentinel-1 images of 11 floods | training and the held-out test | **none stated**; the catalogue metadata says "proprietary", so neither the data nor my trained weights are shared |
| Sentinel-1 scenes, [Copernicus Data Space](https://dataspace.copernicus.eu) | the Sindh maps | free, full and open |
| [Kuro Siwo](https://github.com/Orion-AI-Lab/KuroSiwo-annotations) outlines, Pakistan 2022 | test only | MIT (outline files) |
| [TU Wien flood maps](https://researchdata.tuwien.at/doi/10.48436/zvvmh-nan78), Pakistan 2022 | comparison | CC BY 4.0 |
| [Copernicus EMS](https://mapping.emergency.copernicus.eu/activations/EMSR629) EMSR629, Larkana | second test | free with credit |
| [TerraMind 1.0 base](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base) | pretrained model | Apache-2.0 |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | town positions on the maps | ODbL, © OpenStreetMap contributors |

Sizes, versions, citations and the pretrained U-Net encoder's terms are in [docs/DATA_CARD.md](docs/DATA_CARD.md). Contains modified Copernicus Sentinel data 2022.

## Limitations and next steps

- **This is not an official flood map.** It is a study of methods. Do not use it for rescue, relief or insurance decisions; use Copernicus EMS or the national authorities.
- **Dry ground is called water.** Before the monsoon TerraMind maps 1,236 km² of water, and 831 km² of it is ground the experts mark dry even in September. No optical image of May was checked, so "dry" here is the best evidence, not proof.
- **One flood, three dates, one training run per model.** The intervals cover the choice of ground, not the luck of training. On the official split, three U-Net runs differ by 0.010.
- **The reference is not ground truth.** The outlines were drawn by experts on images, not surveyed, and their files do not say which image was used. All methods fit the 11 September scene best.
- **The input chains differ.** The training images were processed by Google Earth Engine and the Sindh scenes by SNAP, with matching steps. I did not compare the two on the same scene.
- **TerraMind was added after the U-Net's Sindh scores were known.** Nothing in it was tuned on Sindh, but it is a weaker test than one fixed from the start. Whether its pretraining images include Sindh was not checked.
- **TerraMind's maps have seams** at tile borders. Moving the tiles changes 3.4 % of the area and the score by 0.001 (`reports/sindh/tiling_check_run.json`, `tiling_check.csv`).

Next: give the network a radar image from before the flood, since that is what TU Wien and the experts have and my models lack.

## Tool experience summary

- **ESA SNAP 14:** raw Sentinel-1 scenes to calibrated, terrain-corrected images with a `gpt` graph ([snap/s1_grd_to_db.xml](snap/s1_grd_to_db.xml), [scripts/run_snap.py](scripts/run_snap.py)).
- **PyTorch, segmentation_models_pytorch:** U-Net training with a masked loss and early stopping ([src/sarflood/train.py](src/sarflood/train.py)).
- **TerraTorch, TerraMind:** fine-tuning a pretrained satellite model on radar input ([src/sarflood/models.py](src/sarflood/models.py)).
- **Kaggle GPU:** all training runs from one notebook, with results saved after every fold ([kaggle/train_unet.ipynb](kaggle/train_unet.ipynb)).
- **rasterio, GeoPandas, pyproj:** georeferenced rasters, polygons to labels, exact areas ([scripts/score_sindh.py](scripts/score_sindh.py), [src/sarflood/area.py](src/sarflood/area.py)).
- **QGIS (PyQGIS):** a scripted print layout of the scenes and the study region ([qgis/make_coverage_map.py](qgis/make_coverage_map.py), [map](reports/figures/scene_coverage_map.png)).
- **NumPy, SciPy:** Otsu, Lee filter and block bootstrap written from the formulas ([src/sarflood/threshold.py](src/sarflood/threshold.py), [speckle.py](src/sarflood/speckle.py), [evaluation.py](src/sarflood/evaluation.py)).
- **pytest, ruff, GitHub Actions:** tests on small synthetic rasters and on the bundled sample ([tests/](tests), [ci.yml](.github/workflows/ci.yml)).

## Repository layout

```
configs/      training settings, study area, town list
data/         download steps and the bundled sample
docs/         learning notes, experiments, decisions, data card, research log
kaggle/       GPU training notebook
qgis/, snap/  map layout script and SNAP processing graph
reports/      every table and figure quoted above
scripts/      one script per step
src/sarflood/ the package
tests/        unit tests
```

Similar public projects, and how this one overlaps with them, are listed in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md), section 7.

## Citation and licence

Code: MIT ([LICENSE](LICENSE)). The data keeps its own licences, listed above. To cite this work, use [CITATION.cff](CITATION.cff), and please cite the datasets too.

# Data card

Sources, licences and sizes were checked on their official pages on 15 Nov 2026, and again on the day of each download. Every downloaded file was checked against the size and hash its server publishes, where it publishes one; the manifests are in `reports/data/`. Raw data never goes into git. The one exception is a small sample made from open data (section 11). `data/README.md` gives the exact download commands.

## Summary

| # | Data | Size | Licence | Needed for |
| --- | --- | --- | --- | --- |
| 1 | Sen1Floods11, hand-labelled Sentinel-1 chips and labels | 0.735 GB | none stated (see below) | training and the leave-one-event-out test |
| 2 | Kuro Siwo flood outlines for Pakistan 2022 | about 80 MB | MIT (outline files); dataset CC BY | test on the 2022 Sindh flood |
| 3 | Sentinel-1 GRD scenes over Sindh, 2022 | 1.72 GB each; 3 scenes used, 5.2 GB | free, full and open (Copernicus) | case study |
| 4 | TU Wien flood maps for Pakistan 2022 (Roth et al. 2023) | 458 MiB | CC BY 4.0 | comparison of flooded area per date |
| 5 | Copernicus EMS EMSR629 flood outlines (Larkana delineation) | 28.2 MiB (vector package) | free, full and open; source must be credited | second, independent (optical) reference on 30 Aug |
| 6 | District boundaries for Pakistan (geoBoundaries ADM2) | small (one GeoJSON) | public domain | flooded area per district |
| 7 | JRC Global Surface Water (permanent water) | 0.001 GB, the copy inside Sen1Floods11 | free (Copernicus programme) | downloaded with the chips; not used in the scores |
| 8 | Elevation model for terrain correction | downloaded by SNAP as needed | see section 7 | SNAP processing |

Pretrained models and their licences are in section 12.

## 1. Sen1Floods11 (training and held-out events)

| Field | Value | How checked |
| --- | --- | --- |
| Source | https://github.com/cloudtostreet/Sen1Floods11 ; paper (CVPR Workshops 2020) | Opened |
| Content | 4,831 chips of 512 x 512 pixels, 120,406 km², 11 flood events; 446 chips hand-labelled, the rest weakly labelled | Opened (paper) |
| Part used here | Hand-labelled set: `S1Hand` (Sentinel-1), `LabelHand` (labels), `JRCWaterHand` (permanent water), `S1OtsuLabelHand` (authors' Otsu labels) | |
| Size of part used | `S1Hand` 446 files, 0.729 GB; `LabelHand` 0.003 GB; `JRCWaterHand` 0.001 GB; `S1OtsuLabelHand` 0.002 GB. Total 0.735 GB | Computed from the public bucket listing, re-checked |
| Whole dataset | 36.86 GB in the current bucket (v1.1), of which the Sentinel-2 weak chips alone are 25.69 GB | Computed from the bucket listing |
| Sentinel-1 bands | 2 bands, float32: band 1 VV, band 2 VH, in dB; EPSG:4326, 10 m. Processed by Google Earth Engine (`COPERNICUS/S1_GRD`) | Opened (README) |
| Labels | int16: -1 no data, 0 not water, 1 water. Water includes permanent water | Opened (README) |
| Access | Public Google Cloud bucket; plain HTTPS download works (`https://storage.googleapis.com/sen1floods11/v1.1/...`), no account needed | Opened |
| Official split | `flood_train_data.csv` 252, `flood_valid_data.csv` 89, `flood_test_data.csv` 90, `flood_bolivia_data.csv` 15. Random by chip, so every event except Bolivia appears in train, validation and test | Opened, computed |
| Licence | **Not stated.** No licence file in the repository (GitHub API returns no licence); the README and paper state none; the catalogue metadata in the bucket says `"license": "proprietary"` | Opened, re-checked |
| Citation | Bonafilia D, Tellman B, Anderson T, Issenberg E. Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. Proceedings of the IEEE/CVF CVPR Workshops, 2020. DOI 10.1109/CVPRW50498.2020.00113 | Opened |

**Downloaded and checked on 15 Nov 2026** (`scripts/download_sen1floods11.py`, `scripts/check_sen1floods11.py`): 1,789 files, 0.734 GB, all matching the bucket's size and MD5 (`reports/data/sen1floods11_manifest.csv`). All 446 chips have the four layers, are 512 x 512 pixels in EPSG:4326, have labels of only -1, 0 and 1, and their radar and label grids line up (to float rounding, see `DECISIONS.md` D5). Results: `reports/data/data_checks.json`. Per-event summary: `reports/data/chip_counts.csv`. Points worth knowing from that summary:
- 52 of the 446 chips contain no water at all; 26 of them are from Ghana.
- About 10.6 % of labelled pixels are water.
- In arid events the dry land is dark too: the median VH of dry land is about -18 dB in Somalia and Pakistan 2017, against about -14 to -15 dB in Bolivia, Ghana and India, while water sits around -20 to -26 dB. This is the dry-sand risk for Sindh, seen in the training data.
- The official split puts chips of the same event in training and test for 10 of 11 events (`reports/data/official_split_by_event.csv`).

**Hand-labelled chips per event** (event names and Sentinel-1 dates from `Sen1Floods11_Metadata.geojson`; counts from the bucket):

| Event | Sentinel-1 date | Hand-labelled chips |
| --- | --- | --- |
| Bolivia | 2018-02-15 | 15 |
| Cambodia (files named "Mekong") | 2018-08-05 | 30 |
| Ghana | 2018-09-18 | 53 |
| India | 2016-08-12 | 68 |
| Nigeria | 2018-09-21 | 18 |
| Pakistan | 2017-06-28 | 28 |
| Paraguay | 2018-10-31 | 67 |
| Somalia | 2018-05-07 | 26 |
| Spain | 2019-09-17 | 30 |
| Sri Lanka | 2017-05-30 | 42 |
| USA | 2019-05-22 | 69 |
| **Total** | | **446** |

The metadata file also lists Colombia (2018-08-22), which has weak labels only and no hand-labelled chips.

**Pakistan 2017 is not the 2022 flood.** Its chips lie between 68.99 and 72.55 degrees east and 28.04 and 34.35 degrees north (Punjab and northwards), while the Sindh study area lies south of 28.14 degrees north. So no Sen1Floods11 chip shows the 2022 flood or the study area. To be strict, the Sindh results are also reported for a model trained without the Pakistan 2017 chips.

**What follows from the missing licence.** The data is used for research only and never redistributed: the repository holds download scripts, not chips and no pictures of chips. Three scripts draw chips on your own computer after the download (`plot_example_chips.py`, `plot_failure_cases.py` and `plot_lee_check.py`); git ignores their figures. The trained weights are derived from the data, so they are not published.

## 2. Kuro Siwo flood outlines, Pakistan 2022

| Field | Value | How checked |
| --- | --- | --- |
| Source | Outline files: https://github.com/Orion-AI-Lab/KuroSiwo-annotations (folder `polygons/EMSR1111009_Pakistan/aoi/01/r1_v1/`). Dataset: https://github.com/Orion-AI-Lab/KuroSiwo | Opened |
| Event | Activation 1111009, region Pakistan, area of interest "Larkana", reference date 2022-09-10 | Opened (`catalogue.yaml`) |
| Area covered | 67.10 to 69.62 degrees east, 25.30 to 28.97 degrees north (read from the 1 KB `aoi` outline) | Computed |
| Files | `event` (flood outlines): about 63 MB shapefile plus 2.3 MB attributes; `hydro` (permanent water): about 14 MB; `aoi`: 1 KB. Total about 80 MB | Opened (repository file list) |
| Downloaded (19 Nov 2026) | `scripts/download_kurosiwo.py`, from commit b930dd2 of the outline repository: 47,677 flood polygons and 16,768 permanent-water polygons, stored in Web Mercator (EPSG:3857), with no attribute that gives an image date (only shape length and area, and an id for permanent water). Inside the study area: 3,619.5 km² flood and 1,016.2 km² permanent water, no overlap between the two (`reports/sindh/labels_summary.json`) | Computed |
| Labels | Expert photo-interpretation at 10 m. In the gridded dataset: 0 no water, 1 permanent water, 2 flood | Opened (dataset card) |
| How drawn | By hand, by a team of five SAR experts, on the Sentinel-1 GRD images, with two pre-flood images and one post-flood image per event; each expert's work checked by another. Where Copernicus EMS outlines existed, the experts started from them, otherwise from scratch; Copernicus Global Flood Monitoring and TU Wien maps are not mentioned. The paper says nothing specific about the Pakistan event | Opened (paper, arXiv 2311.12056v3 HTML, section 3 and supplement section 4, 22 Nov 2026) |
| Licence | Outline repository: MIT licence file (Orion Lab, 2026). Dataset: "CC BY" in the GitHub README, `cc-by-4.0` on Hugging Face, but the paper text says MIT. Both allow reuse with credit; credit the authors in every map | Opened |
| Why not the full dataset | 43 events, about 0.7 TB for the GRD GeoTIFFs; packed in 20 GB archives that cannot be fetched per event | Opened (Hugging Face file list) |
| Image date | Not stated in the files. Every method fits the outlines best on the 11 Sep 2022 image (all-water IoU 0.637 to 0.708, against 0.535 to 0.585 on 30 Aug; `reports/sindh/scores.csv`), which fits outlines drawn on the 11 Sep pass of orbit 78, the first after the 10 Sep reference date, or one close to it. Still not confirmed by the authors | Computed, not verified |
| Citation | Bountos NI, Sdraka M, Zavras A, et al. Kuro Siwo: 33 billion m² under the water. A global multi-temporal satellite dataset for rapid flood mapping. NeurIPS 2024 Datasets and Benchmarks Track, 37:38105-38121 | Opened (arXiv record) |

How it is used: the outlines are turned into a 10 m label raster on the grid of my processed Sentinel-1 scene and used **only for testing**. They are never used for training, threshold tuning or model choice.

## 3. Sentinel-1 scenes over Sindh, 2022

| Field | Value | How checked |
| --- | --- | --- |
| Source | Copernicus Data Space Ecosystem catalogue, `https://catalogue.dataspace.copernicus.eu/odata/v1/Products` | Queried |
| Product | Sentinel-1A IW GRDH, dual polarisation VV + VH (`1SDV`), 1.72 GB per scene, all marked online | Queried |
| Licence | Free, full and open (Copernicus Legal Notice, https://dataspace.copernicus.eu/terms-and-conditions). Credit line used on every image: "Contains modified Copernicus Sentinel data 2022" | Opened |
| Access | Free Copernicus Data Space account; download by product ID with an access token (`https://download.dataspace.copernicus.eu/odata/v1/Products(<id>)/$value`). Quotas: 4 parallel downloads, 20 MB/s each | Opened (documentation) |
| Revisit | Sentinel-1B stopped working on 23 Dec 2021, so each orbit track was imaged every 12 days by Sentinel-1A alone | Opened (ESA) |

**Chosen track: relative orbit 78, descending, about 01:25 UTC (06:25 Pakistan time).** One scene of this track covers the corners (66.56, 26.63), (69.09, 26.21), (69.42, 27.72) and (66.86, 28.14), which contains Larkana, Mehar, Khairpur Nathan Shah, Johi and Dadu. Manchar Lake lies just south of it, in the next scene along the track. Reasons:
- Roth et al. (2023) report flooded area for exactly these orbit-78 dates (18 Aug, 30 Aug, 11 Sep, 23 Sep), so my areas can be compared with theirs on the same pass.
- The Copernicus EMS outlines for Larkana (EMSR629) were made on 30 Aug 2022, the same day as the orbit-78 pass.
- The Kuro Siwo outlines (reference date 10 Sep) are most likely drawn on the 11 Sep pass.

Coverage was checked by testing the scene outlines from the catalogue against town locations from OpenStreetMap (Nominatim).

| Date (2022) | Role | Product name | Catalogue ID |
| --- | --- | --- | --- |
| 26 May | before the monsoon (main "before" image) | S1A_IW_GRDH_1SDV_20220526T012544_20220526T012609_043375_052E02_E6B6 | f1c2c108-6e60-52ad-9f2a-efcb6bb716e6 |
| 25 Jul | time sequence | S1A_IW_GRDH_1SDV_20220725T012549_20220725T012614_044250_05480F_F767 | 62be0066-f2d0-5584-82b9-88c01268cb80 |
| 6 Aug | time sequence | S1A_IW_GRDH_1SDV_20220806T012549_20220806T012614_044425_054D2F_F0CB | 5e3670eb-b574-5165-9c26-14c47720fc06 |
| 18 Aug | rising water | S1A_IW_GRDH_1SDV_20220818T012550_20220818T012615_044600_0552D9_EDA4 | 0037fb2e-78f9-5640-a9e7-ca626bdc7b9d |
| 30 Aug | during the flood (EMS outlines same day) | S1A_IW_GRDH_1SDV_20220830T012551_20220830T012616_044775_0558C6_E8B2 | 598d80a4-8129-54ea-afff-024acfce152a |
| 11 Sep | test against Kuro Siwo outlines | S1A_IW_GRDH_1SDV_20220911T012551_20220911T012616_044950_055EA1_56C8 | 8621515b-3975-5cfa-9fa4-55a6f8b53db2 |
| 23 Sep | draining | S1A_IW_GRDH_1SDV_20220923T012551_20220923T012616_045125_056484_FD9E | 51ff9994-6a91-518f-bfe5-d3b74245000f |
| 5 Oct | draining | S1A_IW_GRDH_1SDV_20221005T012551_20221005T012616_045300_056A6B_4AED | 65775b86-8807-56a1-a4f7-a7a8f236dea3 |
| 17 Oct | draining | S1A_IW_GRDH_1SDV_20221017T012552_20221017T012617_045475_057019_133A | fc4ed722-c1e1-59e7-b843-28aa8b764d77 |

The same frame is available every 12 days from May to October 2022 (16 dates in the catalogue). Other tracks also cover parts of Sindh: relative orbit 42 (ascending, about 13:36 UTC) covers the whole Dadu and Manchar Lake area in one scene, with dates 15 Aug, 27 Aug, 8 Sep and 20 Sep 2022.

**Downloaded (18 Nov 2026):** the three main scenes, with a free Copernicus Data Space account, by `scripts/fetch_scenes.py`. Each file was checked against the size and MD5 hash in the catalogue before it was kept.

| Date (2022) | File (`data/raw/sentinel1/`) | Bytes | MD5 (catalogue, matched) |
| --- | --- | --- | --- |
| 26 May | S1A_IW_GRDH_1SDV_20220526T012544_20220526T012609_043375_052E02_E6B6.zip | 1,724,829,092 | f46d077bd9d8861e5a140c4ab341be24 |
| 30 Aug | S1A_IW_GRDH_1SDV_20220830T012551_20220830T012616_044775_0558C6_E8B2.zip | 1,724,550,459 | 595422394374062483169ffe0b5dc796 |
| 11 Sep | S1A_IW_GRDH_1SDV_20220911T012551_20220911T012616_044950_055EA1_56C8.zip | 1,724,744,330 | c2fed8982efeaba0894561df05278a3c |

The other six dates (15.5 GB for all nine) were not downloaded.

**Study area** (`configs/study_area.geojson`, `docs/DECISIONS.md` D20): the Qambar Shahdadkot and Dadu districts where all 16 orbit-78 scenes of May to October 2022 and the Kuro Siwo outline area overlap, 13,618.8 km². SNAP output per date: VH (band 1) and VV (band 2) in dB, the reverse of the training chips, 10 m on a WGS84 latitude-longitude grid aligned across dates, cut to 67.17 to 68.55 degrees east and 26.44 to 27.92 north (`data/interim/sentinel1/`, not in git; check reports in `reports/snap/`).

## 4. TU Wien flood maps for Pakistan 2022

| Field | Value | How checked |
| --- | --- | --- |
| Source | https://researchdata.tuwien.at/doi/10.48436/zvvmh-nan78 | Opened, re-checked through the repository API |
| Content | Sentinel-1 flood maps from the TU Wien algorithm (part of Copernicus Global Flood Monitoring), 10 Aug to 23 Sep 2022, 20 m, Equi7Grid | Opened |
| Files | `FLOOD-HM-MASKED.zip` 347.5 MiB, `flood_frequency.tif` 60.2 MiB, `first_flood_detection.tif` 49.9 MiB (457.6 MiB total) | Opened |
| Licence | CC BY 4.0 | Opened |
| Citation | Roth F, et al. Sentinel-1-based analysis of the severe flood over Pakistan 2022. NHESS 23:3305-3317, 2023, and the dataset DOI 10.48436/zvvmh-nan78 | Opened |

Used to compare flooded km² per date over exactly my study area (clipped and resampled to the same grid). It is another algorithm's output, not ground truth.

**Downloaded 22 Nov 2026** (`scripts/download_tuwien.py`): only `FLOOD-HM-MASKED.zip` (347.5 MiB; size and MD5 matched the repository API, record re-checked the same day: version 1.0.0, CC BY 4.0, public). It holds 164 GeoTIFFs, one per Equi7 tile (300 km, `EQUI7_AS020M`, azimuthal equidistant) and Sentinel-1 slice, named by start time and relative orbit, for example `FLOOD-HM-MASKED_20220911T012551__VV_D078_E015N027T3_...tif`. Values: 0 no flood, 1 flood, 255 no data (outside the pass, or masked where the method cannot see floods). The file tags (opened) show VV only, a harmonic reference built from 2019 and 2020, a 5-pixel median filter and the exclusion mask applied. The slices starting at 01:25:51 on 30 Aug and 11 Sep are the same acquisitions as my SNAP scenes. Files list in `reports/data/tuwien_manifest.csv`; raw files in `data/raw/tuwien/` (not in git). Credit on any figure: "TU Wien flood maps (Roth et al. 2023), CC BY 4.0".

## 5. Copernicus Emergency Management Service flood outlines

| Field | Value | How checked |
| --- | --- | --- |
| Source | https://mapping.emergency.copernicus.eu/activations/EMSR629 and https://mapping.emergency.copernicus.eu/activations/EMSR631 | Opened |
| EMSR629 | Activated 29 Aug 2022. Delineation maps for Larkana, Shikarpur and Jacobabad, image date 30 Aug 2022 (SPOT); 158,720 ha flooded in total | Opened |
| EMSR631 | Activated 10 Sep 2022. Sanghar and Khipro; 5,210.9 ha flooded in the Sanghar delineation (PlanetScope) | Opened |
| Files | One vector package (zip) and one PDF map per product. Sizes from the server headers (22 Nov 2026): AOI01 Larkana delineation `EMSR629_AOI01_DEL_PRODUCT_r1_RTP01_v2_vector.zip` 29,557,561 bytes (28.2 MiB), its PDF map 12,129,114 bytes; AOI02 and AOI03 delineation packages 32,556,972 and 10,708,528 bytes (not needed) | Checked (HTTP headers) |
| Terms | Free use, including reproduction, adaptation and combination with other data, "as is"; some data restricted. Credit: "Copernicus Emergency Management Service (© 2022 European Union), EMSR629" | Opened (https://mapping.emergency.copernicus.eu/terms-and-conditions/) |

Terms re-checked on 22 Nov 2026 (page last modified 7 Jun 2023): access is free, full and open under Regulation (EU) 2021/696, and anyone who distributes the data must name the source; the page's link to its citation guidelines returned "page not found", so the credit above, as printed on the product, is used. The server publishes no checksum (its ETag is a multipart hash), so the download is checked by size and its SHA-256 is recorded.

Used to check map agreement on 30 Aug with a map made by different people from a different (optical) sensor.

**Downloaded 22 Nov 2026** (`scripts/download_cems.py`): only the AOI01 Larkana delineation vector package (29,557,561 bytes, size matched the server; SHA-256 in `reports/data/cems_manifest.csv`). It holds 84 files: shapefiles, GeoJSON and KMZ of each layer. Layers used: `areaOfInterestA` (963.5 km², lon 68.07 to 68.44, lat 27.46 to 27.70, inside the processed grid), `observedEventA` (9,690 polygons, all "Flooded area", riverine flood, semi-automatic extraction), `hydrographyA` (lakes, rivers, land subject to inundation) and `imageFootprintA` (1.7 km² of the area marked "Not Analysed"). The source table names the post-event image (SPOT-6/7, 30 Aug 2022, 05:44 UTC, 6 m) and a pre-event Sentinel-2 image of 1 Aug 2022. Raw files in `data/raw/cems/` (not in git). Of the three EMSR629 areas, only Larkana lies in my scene; the town centres of Shikarpur and Jacobabad fall in the previous scene along the same track.

## 6. District boundaries

| Field | Value | How checked |
| --- | --- | --- |
| Source | geoBoundaries, Pakistan ADM2: https://www.geoboundaries.org/api/current/gbOpen/PAK/ADM2/ | Opened (API record) |
| Content | 126 districts, boundary year 2019, built Dec 2023 | Opened |
| Licence | Public domain | Opened |
| Note | District names and borders changed in places after 2019; state the boundary year on every map | |
| Larkana | There is no separate Larkana district in this file: Larkana city (OpenStreetMap point) falls inside "Qambar Shahdadkot", whose area here is 7,309.7 km² (`reports/scenes/study_area_districts.csv`). Jacobabad city falls inside "Jafarabad". Per-district results use the file's names and say so | Computed |

## 7. Supporting layers

- **Permanent water:** JRC Global Surface Water v1.4 (1984 to 2021, from Landsat). Free under the Copernicus programme; cite Pekel et al. (2016) and credit "Source: EC JRC/Google" on maps (Earth Engine catalogue entry, opened). Sen1Floods11 ships a copy cut to each chip (`JRCWaterHand`). For Sindh, permanent water comes from the Kuro Siwo `hydro` layer.
- **Elevation model for terrain correction:** SNAP offers SRTM 1Sec, SRTM 3Sec, Copernicus30m and others. SRTM is chosen to match Earth Engine, which made the training chips with SRTM 30 m. The Copernicus DEM is free worldwide except Armenia and Azerbaijan (Earth Engine catalogue entry, opened). For the Sindh scenes SNAP 14 downloaded the four SRTM 1 arc-second tiles N26E067, N26E068, N27E067 and N27E068 and the EGM96 geoid grid on its own during the first run (`data/interim/sentinel1/2022-05-26_gpt.log`); the later runs reused them.

## 8. Known limits of the data

- Hand-labelled chips are few (446), and some events have very few (Bolivia 15, Nigeria 18), so per-event scores for small events are noisy.
- Sen1Floods11 labels mark all water, including permanent rivers and lakes. Kuro Siwo separates flood from permanent water. Scores are reported for "all water" (comparable across both) and for "flood only" on Sindh.
- Earth Engine processing (training chips) and SNAP processing (Sindh scenes) are not identical. The steps match on paper, but the values were not compared on the same date, so an offset between the two is possible.
- Radar misses floods under crops and in towns, and may call dry sand or smooth bare soil water. These cases are shown, not hidden.
- All reference maps (Kuro Siwo, TU Wien, Copernicus EMS, UNOSAT) are interpretations of satellite images, not field surveys.

## 9. Map layers (downloaded 15 Nov 2026)

Downloaded by `scripts/download_basemap.py` from fixed versions; sizes and SHA-256 hashes in `reports/data/basemap_manifest.csv`.

| Layer | Version | Size | Licence | How checked |
| --- | --- | --- | --- | --- |
| geoBoundaries Pakistan ADM1 (provinces) and ADM2 (districts) | commit 9469f09 of wmgeolab/geoBoundaries, boundary year 2019 | 0.19 MB and 1.08 MB | public domain | API record opened |
| Natural Earth 1:10m rivers and lake centrelines | current file on naciscdn.org | 2.08 MB | public domain ("All versions of Natural Earth raster + vector map data ... are in the public domain") | terms page opened |
| Kuro Siwo Pakistan 2022 area outline (`aoi`) | commit b930dd2 of Orion-AI-Lab/KuroSiwo-annotations | 1 KB | MIT | repository opened |
| Town locations, `configs/places_sindh.csv` | OpenStreetMap Nominatim, 15 Nov 2026, made by `scripts/geocode_places.py` | 11 points | © OpenStreetMap contributors, ODbL (credited on every map) | looked up |

Mehar is not in the town list: OpenStreetMap returns only the Mehar sub-district boundary and a village of the same name in Khairpur district, not the town, so it is left out rather than placed by guess.

## 10. Sentinel-1 scene list (reproducible)

`scripts/search_scenes.py` queries the Copernicus Data Space catalogue (no account needed) and writes every IW GRDH scene over the study area from May to October 2022 to `reports/scenes/sindh_2022_scenes.csv`, with outlines in `reports/scenes/sindh_2022_footprints.geojson`. On 15 Nov 2026 it found 137 scenes on five tracks: relative orbit 78 (descending) 32, orbit 42 (ascending) 45, orbit 144 (ascending) 30, orbit 5 (descending) 15 and orbit 151 (descending) 15. The coverage map `reports/figures/scene_coverage_map.png` is drawn from these files by `qgis/make_coverage_map.py`.

## 11. Bundled sample (`data/sample/`)

One 10 km x 10 km block of the 11 Sep 2022 scene, so that `scripts/demo.py` runs without downloads. Made by `scripts/make_sample.py`.

| File | Content | Source and terms |
| --- | --- | --- |
| `sindh_2022-09-11_radar.tif` | VV and VH in dB x 100 | made from Sentinel-1 data processed with SNAP; free, full and open. Contains modified Copernicus Sentinel data 2022 |
| `sindh_2022-09-11_maps.tif` | water maps of the Lee threshold, the U-Net and TerraMind | this project |
| `sindh_2022-09-11_outlines.tif` | 0 dry, 1 permanent water, 2 flood | rasterised from the Kuro Siwo outlines (section 2), MIT licence (text in `data/sample/LICENSE-KuroSiwo.txt`), credit to the authors |

## 12. Pretrained models

| Model | Used for | Licence | Shared here? |
| --- | --- | --- | --- |
| TerraMind 1.0 base (https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base) | starting weights of the TerraMind runs | Apache-2.0 (model card, checked 29 Dec 2026) | no, downloaded from Hugging Face when training |
| ResNet-34 ImageNet weights (https://huggingface.co/smp-hub/resnet34.imagenet, from torchvision) | starting weights of the U-Net encoder | the model card says "other" and names no licence; the ImageNet pictures behind the weights are limited to non-commercial research | no, downloaded by segmentation_models_pytorch when training |
| The U-Net and TerraMind models trained in this project | all network results | not published, because Sen1Floods11 states no licence | no; SHA-256 of the files in `reports/sindh/frozen_settings*.json` |

TerraMind was pretrained on a global collection of satellite images (TerraMesh). Whether it contains unlabelled images of Sindh was not checked. Citation: Jakubik J, et al. TerraMind: large-scale generative multimodality for Earth observation. ICCV 2025, arXiv 2504.11171. The Kuro Siwo flood outlines were never used to train any model here.

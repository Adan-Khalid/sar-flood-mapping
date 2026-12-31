# Learning notes

The maths and the design choices behind each core part of this project, in the order they were built. Each section ends with a few questions and short answers. Numbers quoted here come from files in `reports/`.

## 1. Testing on floods left out of training (leave one event out)

**Code:** `src/sarflood/splits.py`, tests in `tests/test_splits.py`, folds written to `reports/splits/loeo_folds.csv`.

**Why.** A flood map is always made for a flood that is happening now, somewhere the model has not seen. The official Sen1Floods11 split shuffles chips at random, so 10 of its 11 events have chips in both training and test (`reports/data/official_split_by_event.csv`). Neighbouring chips of the same flood share the same sensor pass, land cover and water state, so a model can do well on the test chips by recognising the event rather than by recognising water.

**How.** For each of the 11 events: test on all its chips, train on the other 10 events. Validation chips for early stopping are a fixed random 15 % of each training event (seed 42), so all 10 training events are represented and the test event is never touched. `check_folds` raises an error if any chip has two roles, if the test event appears in training, or if a chip is never tested.

**What it showed so far.** For a one-number model the shuffled split hardly matters: on the same 90 official test chips, the VH threshold tuned on the official training chips scores pooled IoU 0.534, and the thresholds tuned with each event held out score 0.529 (`reports/baselines/official_split.csv`, `reports/baselines/per_chip.csv`). A threshold has nothing to memorise. For the U-Net the gap is larger: on the same 90 chips, the model trained on the official split scores 0.673 and the held-out-event models score 0.650, a difference of 0.023 IoU, even though the official model saw fewer training chips (252 against about 370) (`reports/comparison/official_vs_held_out.csv`). Seeing other chips of the same flood helps. Two more training runs with seeds 1 and 2 give 0.669 and 0.680, so the gap is 0.020 to 0.030 for every seed (mean 0.024; `reports/comparison/official_seeds.csv`): larger than the 0.010 spread between seeds, and about four times the threshold's gap (0.005). The held-out-event side is still one seed per fold.

**Alternatives rejected.**
- Random split by chip: leaks events, as above. Kept only to compare with published numbers.
- One whole event as validation in each fold: a cleaner test of model selection, but it removes a second event from training when there are only 446 chips. Can be revisited if networks overfit their validation set.
- Spatial blocks inside one event: still the same flood and the same pass.

**Questions and short answers**
1. *Why not just use the dataset's official test set?* Because it contains chips from the same flood events as training, so it measures how well the model knows those floods, not how it does on a new one.
2. *What does "leakage" mean here, and how do you test for it?* Any information from the test event reaching training, validation, normalisation or threshold tuning. The code checks set overlaps and event membership for every fold and fails loudly.
3. *Why is the mean over 11 events not enough on its own?* Events differ a lot (VH threshold IoU from 0.14 for Somalia to 0.76 for Cambodia), so I report every event and the worst one. A responder cares most about where the method fails.

## 2. Classic water thresholds (Otsu, and one tuned threshold)

**Code:** `src/sarflood/threshold.py`, tests in `tests/test_threshold.py`, evaluation in `scripts/evaluate_thresholds.py`.

**The physics.** Calm water reflects the radar pulse away from the satellite (like a mirror), so it returns very little energy and looks dark. Land scatters part of the pulse back. In decibels the two form separate humps: in the training chips, water is centred near -26 dB in VH and dry land near -15 dB (`reports/figures/threshold_histograms.png`). VH (sent vertical, received horizontal) needs the surface to change the polarisation, which rough land does and smooth water does not, so VH separates them better than VV here.

**Otsu (1979).** Treat the histogram as two classes split at threshold `t`. Otsu picks the `t` that maximises the between-class variance

`sigma_B^2(t) = w0(t) w1(t) (m0(t) - m1(t))^2`

where `w0, w1` are the shares of pixels below and above `t` and `m0, m1` their means. This is the same as minimising the variance inside each class. With cumulative sums it costs one pass over the histogram: `sigma_B^2 = (mT w0 - mu)^2 / (w0 (1 - w0))`, with `mu` the cumulative first moment and `mT` the overall mean.

**Design choices.**
- Fixed bins of 0.1 dB from -50 to +10 dB, values outside clipped into the end bins. Every threshold is a bin edge, so "water if value < t" can be counted exactly from histograms, which made scoring all 446 chips and 13 method variants take about 2.5 minutes on the laptop.
- The test `test_otsu_matches_brute_force_on_skewed_data` checks the fast version against a slow one that tries every edge.
- Otsu runs on all valid radar pixels of a chip, never using labels.
- The tuned threshold tries every edge and keeps the one with the highest pooled water IoU on the 10 training events. It came out between -23.5 and -22.9 dB in VH across the 11 folds (`reports/baselines/thresholds.csv`).

**What happened** (`reports/baselines/loeo_summary.csv`, mean water IoU over the 11 held-out events):

| Method (VH) | Mean IoU | Worst event | False water on the 52 chips with no water |
| --- | --- | --- | --- |
| Otsu on each chip | 0.227 | 0.089 (Ghana) | 332 km² |
| Otsu on the whole event | 0.428 | 0.121 (Somalia) | 84 km² |
| One tuned threshold | 0.464 | 0.140 (Somalia) | 29 km² |
| Tuned threshold after Lee filter | 0.505 | 0.150 (Somalia) | 23 km² |

Otsu on a single chip fails because it always splits the histogram in two, even when a chip has only land: it then calls the darker half of the land water. On a whole event there is enough water for two real humps. Arid events (Somalia, Pakistan 2017) are worst for every threshold because dry, smooth ground is nearly as dark as water (median dry-land VH about -18 dB there, `reports/data/chip_counts.csv`). That is exactly the risk for Sindh.

**Alternatives rejected or deferred.**
- `skimage.filters.threshold_otsu`: fine, but the point is to own and test the method; the brute-force test plays the role of the reference.
- Tiled or split-based thresholding (Martinis et al. 2009, Chini et al. 2017), which only uses tiles whose histogram really has two humps: the operational fix for the single-chip failure. A candidate improvement for the Sindh scenes.
- Kittler-Illingworth minimum-error thresholding: assumes two Gaussian classes; not tried.

**Questions and short answers**
1. *Why does Otsu invent water on a chip with no water?* It always returns a split that maximises between-class variance, even for one hump, so half of the land is labelled water. You need a check that the histogram is really bimodal, or a larger area with real water in it.
2. *Why VH rather than VV?* Smooth water barely changes the polarisation, so the cross-polarised return is very low, while rough land and vegetation depolarise the signal. Here the tuned VH threshold beat VV (0.464 vs 0.409 mean IoU).
3. *Is a threshold tuned on labelled data still a "classic" method?* Yes, it is one number learned from data; it shows how far a fixed dB cut can go, and gives networks a fair, strong baseline rather than a weak one.

## 3. Lee speckle filter

**Code:** `src/sarflood/speckle.py`, tests in `tests/test_speckle.py`, ENL measurement in `scripts/measure_enl.py`, figure drawn by `scripts/plot_lee_check.py` (it shows a training image, so it is not in the repository).

**Speckle.** Each radar pixel adds up echoes from many scatterers with random phases, so even a uniform field gives a grainy image. The usual model is multiplicative: observed intensity `z = x v`, where `x` is the true backscatter and `v` a random factor with mean 1 and variance `Cu^2 = 1 / ENL`. ENL, the equivalent number of looks, says how much averaging the product already has; for Sentinel-1 IW GRD High Resolution ESA gives 5 x 1 looks and ENL 4.4 (SentiWiki, "S1 products", Table 6).

**Lee (1980).** In a window with mean `m` and sample variance `var`, the local coefficient of variation is `Ci = sqrt(var) / m`. Lee's linear estimate is

`x_hat = m + w (z - m)`, with `w = 1 - Cu^2 / Ci^2`

If the window varies no more than speckle alone (`Ci <= Cu`), `w = 0` and the output is the window mean. Over a strong edge or bright target, `Ci` is large, `w` approaches 1 and the pixel keeps its value.

**Lee or Kuan?** Solving the linear minimum-mean-square-error problem exactly for the multiplicative model gives `w = (1 - Cu^2 / Ci^2) / (1 + Cu^2)`, which is the Kuan filter (Kuan et al. 1985). The Lee weight `1 - Cu^2 / Ci^2` follows if the noise model is linearised first (`z ≈ x + m (v - 1)`, so `var_z ≈ var_x + m^2 Cu^2`), which removes the `1 + Cu^2` factor. (I derived both from the noise model; the original papers are paywalled and I have not read them in full.) My first plan wrote the Kuan form by mistake. I read SNAP's source (`SpeckleFilters/Lee.java` in the ESA microwave toolbox) and it uses `w = 1 - Cu^2 / Ci^2`, an n - 1 sample variance and "Ci < Cu gives the mean", so my code does exactly that. `test_matches_snap_logic_pixel_by_pixel` compares the fast version with a pixel-by-pixel copy of SNAP's logic to 1e-9.

**Design choices.**
- Filter linear intensity, never dB: speckle is multiplicative in intensity, and averaging in dB biases the mean low.
- NaN pixels are ignored by their neighbours and stay NaN; pixels outside the image do not count.
- ENL 4.4, checked on the data: across 958,091 9 x 9 windows of dry land, the most common ENL is 4.25 to 4.5 in VH and 4.5 to 4.75 in VV (`reports/speckle/enl_summary.csv`). Mixed windows give lower values; terrain-correction resampling makes neighbours correlated and gives higher ones.
- 7 x 7 window, a common default; the output matches SNAP's own filter on a piece of the 30 Aug scene (section 11).

**Something the tests taught me.** I expected a sharp water edge to be kept exactly. It is not: with water at 0.002 (-27 dB) beside land at 0.2 (-7 dB), a 7 x 7 window straddling the edge pulls the last water pixel up to 0.017 (-17.7 dB). That is far better than a plain average (0.087, -10.6 dB) but it can push shoreline pixels above a -18 dB water threshold. Refined Lee was designed for this (it uses edge-aligned sub-windows).

**Effect on thresholds** (`reports/baselines/loeo_summary.csv`): Lee improved every threshold variant, for example tuned VH from 0.464 to 0.505 mean IoU, and false water on the dry chips from 29 to 23 km².

**Effect on the U-Net** (`reports/comparison/lee_effect.csv`, `lee_effect_by_event.csv`, figure `reports/figures/lee_effect.png`). I trained the same U-Net again on all 11 held-out-event folds with every chip Lee-filtered first (`configs/unet_resnet34_lee.yaml`; nothing else changed). The two halves of the experiment give different answers:

| | Mean IoU without Lee | With Lee | Change (bootstrap 95 % interval) | Events better |
| --- | --- | --- | --- | --- |
| Threshold tuned on the other 10 events (VH) | 0.464 | 0.505 | +0.041 (+0.019 to +0.066) | 10 of 11 |
| U-Net, ResNet-34 encoder (VV + VH) | 0.579 | 0.574 | -0.006 (-0.027 to +0.013) | 6 of 11 |

The threshold decides each pixel on its own value, so removing speckle directly removes wrong decisions. The U-Net already looks at a neighbourhood: its first convolutions can learn their own smoothing, and the training data teaches it how much. On average, filtering first made it more cautious: mean precision rose from 0.733 to 0.764 and mean recall fell from 0.715 to 0.684. It gained most on the two arid events that are hardest for every method (Somalia +0.033, Pakistan 2017 +0.026) and lost most on Ghana (-0.077), Sri Lanka (-0.048) and Bolivia (-0.040). One possible reason for the losses is that the filter blurs small water bodies into their surroundings; I have not checked that on the chips. With one seed per fold, single-event changes of a few hundredths are within run-to-run noise (three seeds on the official split already differ by 0.010 on 90 chips; see section 1), so the safe conclusion is "no measurable gain for the network". The Sindh maps therefore use the U-Net without the filter, and the threshold baseline with it (`docs/DECISIONS.md`, D18).

**Alternatives.** Boxcar mean (blurs edges), median, Refined Lee and Lee Sigma (better edges, more parameters), Gamma-MAP (assumes a gamma-distributed scene), learned despeckling (needs training data). Lee is the simplest adaptive filter and easy to check against SNAP, so it comes first.

**Questions and short answers**
1. *Why must the filter work on linear intensity and not dB?* Speckle is a multiplicative factor with mean 1 in intensity. In dB it becomes additive but with a negative mean (the log of a mean-1 variable has a mean below 0), so averaging dB values gives a biased, too-dark result.
2. *What does ENL mean, and how would you measure it?* The number of independent looks that would give the same speckle strength; for intensity it is `mean^2 / variance` over a uniform area. I measured it over many dry-land windows and took the most common value.
3. *What is the difference between the Lee and Kuan filters?* Both are local linear estimators of the form `m + w (z - m)`. Kuan is the exact linear MMSE solution with `w = (1 - Cu^2/Ci^2) / (1 + Cu^2)`; Lee linearises the noise model and uses `w = 1 - Cu^2/Ci^2`, which keeps edges slightly better and is what SNAP implements.
4. *Speckle filtering helped your threshold. Why didn't it help your U-Net?* A threshold judges one pixel at a time, so speckle turns straight into wrong pixels. A convolutional network sees a neighbourhood and learns how much to smooth from the labels; a fixed filter in front of it removes information it could have used (small water patches) as well as noise. On 11 held-out events the change was -0.006 IoU with an interval that includes zero.

## 4. Flooded area on the ellipsoid

**Code:** `src/sarflood/area.py`, tests in `tests/test_area.py`.

**Problem.** Sen1Floods11 chips are on a latitude-longitude grid with pixels of 8.98e-5 degrees. A degree of longitude shrinks with the cosine of latitude, so a pixel is about 10.0 m wide near the equator (Somalia) but 7.9 m in Spain and 7.8 m in the USA chips, while its height stays about 9.95 m (`reports/data/chip_stats.csv`). Counting pixels times 100 m² would overstate area away from the equator.

**Maths.** The area between two parallels on the WGS84 ellipsoid, over a longitude step `dlambda` in radians, is

`A = (a^2 dlambda / 2) (q(phi2) - q(phi1))`

`q(phi) = (1 - e^2) [ sin(phi) / (1 - e^2 sin^2(phi)) - (1 / (2e)) ln((1 - e sin(phi)) / (1 + e sin(phi))) ]`

with `a = 6,378,137 m` and `e` the eccentricity (Snyder 1987, eq. 3-12). Every pixel in a row has the same area, so the area of a mask is the sum over rows of (water pixels in the row) x (row pixel area).

**Checks.**
- All cells of a global 1-degree grid add up to the closed-form surface of the ellipsoid, `2 pi a^2 [1 + (1 - e^2)/(2e) ln((1 + e)/(1 - e))]`, to 1e-10.
- A 1 x 1 degree cell over northern Sindh matches pyproj's geodesic polygon area (an independent method) to 1e-6.
- For projected rasters in metres (for example UTM zone 42N for Sindh) the area is count x pixel size. UTM is not equal-area, but its areal scale factor across the orbit-78 Sindh scene is between 0.99935 and 1.00066 (pyproj `get_factors`), so the error is under 0.07 % there.

**Alternatives.** Reproject every chip to an equal-area grid (costs a resampling step and slightly changes the mask), use `cos(latitude)` on a sphere of radius 6,371 km (0.18 % too large at 26 degrees north, 0.45 % at the equator and 0.57 % too small at 60 degrees, computed against the ellipsoid formula), or turn masks into polygons and use geodesic area (slow for millions of pixels).

**Questions and short answers**
1. *Why not just multiply the pixel count by 100 m²?* On a latitude-longitude grid the pixel width depends on latitude. In the Spain chips a pixel is about 7.9 m x 9.95 m, or 78 m², so counting 100 m² per pixel would overstate area by about 28 %.
2. *How did you check the formula without trusting it?* By an independent method: pyproj's geodesic polygon area for the same cell, plus the total area of the ellipsoid.
3. *When is UTM good enough for area?* Inside one zone and near its central meridian the areal scale factor is close to 1 (within 0.07 % over the Sindh scene), which is far below the uncertainty of a flood map. For areas spanning several zones, use an equal-area projection.

## 5. How the score is averaged matters

**Code:** `src/sarflood/metrics.py`.

I pool TP, FP and FN over all pixels of an event, then compute IoU = TP / (TP + FP + FN). The alternative, averaging the IoU of each chip, is undefined for chips with no water and gives small chips as much weight as large floods. The difference is large: the dataset authors' own Otsu labels on Bolivia score 0.718 pooled but 0.474 as a mean over chips (`reports/baselines/per_chip.csv`). So a number from another paper is only comparable if the averaging is the same; the Sen1Floods11 paper reports 0.386 for its Otsu row on Bolivia, and neither of my two numbers reproduces it.

**Question and short answer.** *Why can two papers report very different IoU for the same method and data?* Pooled vs per-image averaging, which pixels are excluded (no data, permanent water), and whether the score is for all water or only flood water. Always state the averaging rule next to the number.

## 6. The U-Net training loop

**Code:** `src/sarflood/data.py`, `src/sarflood/models.py`, `src/sarflood/train.py`, `scripts/train_unet.py`, config `configs/unet_resnet34.yaml`, tests in `tests/test_training.py`. Training runs on a Kaggle GPU (`docs/RUN_ON_KAGGLE.md`); a CPU check run timed 80 to 123 seconds per epoch for only 16 training chips (`reports/unet/cpu_timing_check/`).

**The network.** A U-Net has an encoder that shrinks the image step by step while learning features (edges, textures, then larger shapes), a decoder that grows it back to full size, and skip connections that copy fine detail from each encoder level to the matching decoder level, so the water edges come out sharp. The encoder here is a ResNet-34 pretrained on ImageNet photographs (segmentation_models_pytorch). Its first convolution expects 3 colour channels; the library adapts it to the 2 radar channels (VV, VH). Output: one number per pixel (a logit); `sigmoid(logit) > 0.5` means water.

**Inputs.** VV and VH in dB, clipped to -50 to +10 dB, then standardised with the mean and standard deviation of the **training chips of that fold only** (stored with each saved model). Missing radar values become 0, the training mean, and are also left out of the loss.

**Loss.** Binary cross-entropy plus soft Dice, both over valid pixels only (`masked_bce_dice`):
- Cross-entropy scores each pixel on its own. With only about 10.6 % of labelled pixels being water, a model can get a low cross-entropy by leaning towards "dry".
- Soft Dice, `1 - (2 sum(p t) + 1) / (sum(p) + sum(t) + 1)`, scores the overlap of the whole water area, so missing water costs a lot even when water is rare. It is computed over the whole batch so a batch of water-free chips still gives a defined value.
- The mask removes pixels labelled -1 (no label) and pixels without radar data. A test checks that changing the label under the mask does not change the loss.

**Training.** AdamW (learning rate 3e-4, weight decay 1e-4) with a cosine schedule, batches of 8 whole 512 x 512 chips, mixed precision on GPU. Each training chip is shown in one of its 8 orientations (4 rotations, with or without a flip) at random, since water has no preferred direction. After each epoch the model is scored on the validation chips (from the training events only) with the same pooled IoU as the final test; the best epoch is kept, and training stops after 10 epochs without improvement. Seeds are fixed (`seed: 42`), and augmentation draws from PyTorch's generator, which PyTorch seeds separately for each data-loading worker.

**Design choices and alternatives.**
- Pretrained ResNet-34 rather than random weights: about 370 training chips per fold is very little for a network with millions of parameters, and generic image filters are a better start than noise. Training from scratch is a possible ablation.
- Whole chips, no random crops: chips are already small (512 x 512), and whole chips keep the full context of rivers and fields. Crops would allow larger batches if GPU memory runs short.
- Threshold 0.5, not tuned: tuning it on the test event would leak; tuning it on the validation chips is a possible later step.
- Not used yet: speckle or brightness augmentation (to mimic different sensors or calibration). A candidate if the Sindh scenes processed in SNAP look different from the training chips.

**What happened** (`reports/comparison/`, `reports/unet/unet_resnet34_loeo/`). Over the 11 held-out events the U-Net reached mean water IoU 0.579 against 0.505 for the best threshold (tuned VH after a Lee filter). It was better on 9 of 11 events; the mean gain was +0.074 with a bootstrap 95 % interval of 0.033 to 0.124 (resampling events, 10,000 draws). It also halved the threshold's flooded-area error on average (21.8 % against 35.1 %). It did not fix the hardest cases: Pakistan 2017 (0.238) and Somalia (0.265) stay worst, and on Pakistan 2017 it predicted about twice the labelled water area. On those two events early stopping chose epoch 4 and epoch 5, a sign that what helps on the validation events does not carry over to dry regions. The figure drawn by `scripts/plot_failure_cases.py` (not in the repository, because the training data states no licence) shows the three failure types: dark field patches called water where the label says dry, dark dry ground confused with water, and water the label marks in areas that are only mid-grey in VH (probably water among vegetation), which the network misses. Re-running four of these chips on the laptop CPU gave exactly the counts recorded on the Kaggle GPU (`failure_cases_check.csv`).

**The models used on Sindh** (`reports/unet/unet_resnet34_final/run_info.json`, D14). Once the held-out tests were done, the same settings were trained on all 11 events (381 training and 65 validation chips) and on all except Pakistan 2017 (357 and 61). Their validation IoU, 0.772 and 0.775, is measured on chips from the training events, so it is not a test score and is higher than any held-out number; it is recorded only to show the runs trained normally (best epochs 16 and 8). The test for these two models is the Sindh 2022 scenes.

**Questions and short answers**
1. *Why mask pixels in the loss rather than set them to "dry"?* Pixels labelled -1 have no ground truth (for example clouds in the optical image used for labelling). Calling them dry would teach the model wrong answers; masking just leaves them out.
2. *Why add Dice to cross-entropy?* Water is a small share of pixels. Cross-entropy alone rewards predicting dry everywhere; Dice measures the overlap of the water area itself, so it pushes the model to find water.
3. *How do you make sure nothing from the test flood leaks into training?* The fold code checks it; the normaliser, early stopping and model choice use only training events; the threshold is fixed at 0.5; the test event is only predicted once, at the end, with the frozen model.

## 7. From a Sentinel-1 scene to an image the models can use (SNAP)

**Code:** graph `snap/s1_grd_to_db.xml`, run by `scripts/run_snap.py`; study area from `scripts/make_study_area.py` (`configs/study_area.geojson`); checks in `reports/snap/<date>.json` and `scripts/check_sindh_stack.py`.

**Why SNAP, and why these steps.** The training chips came from Google Earth Engine's Sentinel-1 collection, which is made with the same ESA toolbox: precise orbit, thermal noise removal, border noise removal, calibration to sigma nought, terrain correction with SRTM 30 m, then dB. The graph repeats those steps so the Sindh images look like the training data to the network.

1. **Apply-Orbit-File.** The scene carries a predicted orbit; the precise orbit file, published about three weeks after the pass (for 26 May, 30 Aug and 11 Sep the files are dated 15 Jun, 19 Sep and 1 Oct, in the gpt logs in `data/interim/sentinel1/`), says much more exactly where the satellite was. Position errors turn directly into map position errors.
2. **Thermal noise removal.** The receiver adds its own noise, which ESA measures and provides per range and azimuth position. Subtracting it makes dark surfaces darker and more even across the swath. Where the real signal is close to the noise (calm water, smooth sand), the difference can be almost zero: on 26 May, 1.3 % of VH pixels in the study area are below -50 dB, some near -105 dB, and on 30 Aug and 11 Sep, with much of the area under water, 4.8 % and 4.1 % (`reports/snap/stack_check.csv`). Thresholds do not mind (those pixels are dark either way), and the network clips its input at -50 dB (`CLIP_DB` in `src/sarflood/data.py`).
3. **Border noise removal.** Strips along the image edges hold invalid low values from the GRD processing; they are cut off.
4. **Calibration.** Turns the stored digital numbers into backscatter, sigma nought: `sigma0 = |DN|^2 / A^2`, where `A` comes from the calibration table inside each product. Only after this are values comparable between dates and with the training chips.
5. **Subset.** Cuts the study area out early, in radar geometry, so the slow steps work on about half the scene (the 22,426 km² box against 43,591 km² for the 26 May scene outline). The laptop has 15.7 GB of memory, below the 16 GB often advised for SNAP.
6. **Terrain correction (Range-Doppler).** A radar measures distance, not position, so hills lean towards the satellite in the raw image. For every output map pixel, SNAP takes its height from the SRTM 1 arc-second elevation model, finds when and at what range the satellite saw it, and samples the radar image there. Output: 10 m pixels on a latitude-longitude grid, like the chips.
7. **Same grid for every date.** With `alignToStandardGrid`, pixel centres sit at whole multiples of 8.983 x 10^-5 degrees from longitude 0, latitude 0. The 26 May output starts 747,732.5 pixels east and 310,804.5 pixels north of that origin: whole pixels plus the half pixel from corner to centre. So before and after images share pixels exactly, and change detection needs no resampling (which would blur water edges).
8. **Decibels.** `10 log10(sigma0)`, as in the chips.

**Things the output check caught.** SNAP's GeoTIFF has no band names and no no-data value in its own tags; both live only in SNAP's embedded header. The bands are VH first and VV second, the reverse of the training chips (VV, VH), and pixels outside the swath are 0. `run_snap.py` now copies the names and the no-data value into the GeoTIFF tags (`label_output`), and the network input must swap the bands. Without the check, the network would have been fed VH as VV and the corner of the image as land with 0 dB backscatter.

**Three dates on one grid** (`reports/snap/stack_check.csv`, `reports/figures/sindh_vh_by_date.png`). 26 May, 30 Aug and 11 Sep have the same coordinate system, pixel grid and size, and 99.8 % of the study area has data on each date. The dark end of the VH histogram grows with the flood: the 5th percentile is -34.0 dB on 26 May, -49.0 dB on 30 Aug and -45.2 dB on 11 Sep. The maps also show a band in the west (about 67.45 to 67.6 degrees east) that is already dark on 26 May, before the monsoon, so a dark pixel on a flood date is not proof of flooding there; the before image and the permanent-water layers are needed to tell the two apart.

**Questions and short answers**
1. *Why is terrain correction needed even on a flat flood plain?* The image is still in radar geometry (rows are pulse times, columns are ranges), not on a map grid; terrain correction puts every pixel at its true latitude and longitude. Hills at the edge of the area (here the Kirthar range to the west) also shift and stretch, and the elevation model corrects that.
2. *After thermal noise removal you see pixels at -100 dB. Are they real?* No. They are places where the measured power is almost exactly the noise level, so the subtraction leaves almost nothing. Treat them as "very dark", clip them (here at -50 dB), and never average dB values that include them.
3. *Why put every date on the same grid instead of resampling later?* Resampling interpolates between pixels, which mixes water and land at every shoreline and changes the dark values that a threshold or network relies on. Aligning in the terrain-correction step means each ground pixel has one value per date, made the same way.
4. *You want an 80 m overview of a 10 m radar image in dB. Why not just average the dB values?* dB is a logarithm, so the mean of dB values is the log of the geometric mean of the power, not of the mean power. For speckle with L looks the gap is `10 log10(e) (psi(L) - ln L)`: -2.5 dB for one look and -0.5 dB for L = 4.4 (computed with `scipy.special.digamma` and confirmed by simulation). Near-zero pixels make it much worse: one -105 dB pixel in a block whose other 61 pixels are at -20 dB gives -21.4 dB as a dB average but -20.07 dB as a power average. So `check_sindh_stack.py` converts to power, averages, then goes back to dB (`block_mean_db`); my first version averaged dB values and drew the maps too dark.

## 8. From chips to a whole scene: tiles, frozen settings, change against 26 May

**Code:** `src/sarflood/scene.py` (`tiles`, `predict_window`), `scripts/map_sindh.py`; tests in `tests/test_scene.py`; settings in `reports/sindh/frozen_settings.json`.

**Why tiles.** The network was trained on 512 x 512 chips, and a Sindh image is 15,363 x 16,476 pixels. The network is fully convolutional, so it accepts any size divisible by 32, but memory does not: the last decoder block alone holds 16 channels at full resolution, 15,363 x 16,476 x 16 x 4 bytes = 16.2 GB, while the laptop has 15.7 GB in total. So the scene is cut into 1,024 x 1,024 tiles.

**Why a margin.** Every convolution pads the edge of its input with zeros, and pixels near a window edge see less of their surroundings than pixels in the middle. Each tile is therefore read with 64 extra pixels on every side (1,152 x 1,152), the network runs on that, and only the central 1,024 x 1,024 core goes into the map. The cores cover the scene exactly once (`test_tile_cores_cover_every_pixel_once`), so no pixel is counted twice and nothing has to be blended. Windows that reach outside the image are filled with "missing", which becomes 0 after normalisation: the training mean, the same value missing pixels got in training. The cost is (1,152 / 1,024)^2 = 1.27 times the work of tiles without a margin.

**Inputs exactly as in training.** The SNAP file stores VH first; `read_bands` picks the bands by name and passes VV, then VH, to `Normaliser.apply_arrays`, which clips to -50 to +10 dB and uses the mean and standard deviation saved inside the model file. `test_predict_window_keeps_band_order_shape_and_missing_pixels` uses a fake network that returns the normalised VH band, so a swapped band order would fail it.

**Settings frozen before the first map.** The thresholds for Sindh are tuned like the final U-Net: on all 11 events at once (the pooled water and dry histograms of all 446 chips in `reports/baselines/pooled_histograms.csv`), not on any Sindh pixel. Before the first map, `map_sindh.py` writes these thresholds, the U-Net probability threshold (0.5) and the SHA-256 hash of each model file to `frozen_settings.json`; every later run recomputes them and stops if anything differs. So when the 11 Sep maps are scored against the expert outlines, the settings are the ones written down before mapping.

**Otsu on the scene.** The unsupervised baseline computes its threshold from the histogram of Lee-filtered VH inside the study area, separately for each date. It needs no labels, but it assumes the histogram has two clear modes (water and land), which is weak before the monsoon, when there is little water.

**Change against 26 May.** "New water" is ground that a method calls water on the date and dry on 26 May, before the monsoon. It removes rivers and lakes that were already there, and also ground that the method wrongly calls water on every date (smooth, dry soil looks like water to a radar). It cannot see flooding on ground that was already dark in May, and it counts any other change (an irrigated field, a harvested crop) as new water.

**Questions and short answers**
1. *Why not run the network on the whole scene at once, and why keep only the core of each tile?* Memory: one full-resolution feature map of 16 channels is 16 GB here. Cores with a margin keep the pixels that saw their full surroundings and cover every pixel once, at 1.27 times the cost; averaging overlapping tiles would smooth seams but costs 2 to 4 times as much.
2. *Why hash the model files and freeze the thresholds before mapping?* So the Sindh test stays a test: if a threshold or model could change after looking at the Sindh maps, the score against the expert outlines would be optimistic. The hash proves the scored model is the one trained before Sindh was seen.
3. *What does subtracting the 26 May map fix, and what does it get wrong?* It removes permanent water and dry ground that is dark on every date. It misses floods on ground already dark in May, and it counts other changes as flood. It is a rule, not a measurement: the expert outlines on 11 Sep measure how well it works.

**What the first maps show** (`reports/sindh/water_km2.csv`, `reports/figures/sindh_water_maps.png`). On 30 Aug the U-Net maps 7,221 km² of water in the study area and the Lee threshold 6,634 km²; on 11 Sep, 5,936 and 5,665 km². The warning sign is 26 May, before the monsoon: the methods already call 3,081 to 5,374 km² water, mostly a band west of the plain that is dark in the radar image before any rain. In Dadu district the Lee threshold even maps more water on 26 May than on 30 Aug. This is the same failure as on the Pakistan 2017 and Somalia chips (smooth dry ground as dark as water), and the U-Net trained with the Pakistan 2017 chips calls 1,596 km² less of it water than the one trained without them. These areas alone do not say which map is right; section 9 scores the 11 Sep maps against expert outlines. What the May band really was is still open (no optical image of late May 2022 has been checked).

## 9. Scoring the Sindh maps against expert outlines

**Code:** `scripts/score_sindh.py` (label raster, three scores, intervals), `sarflood.evaluation.bootstrap_pooled_iou` (tests in `tests/test_evaluation.py`); figures from `scripts/plot_sindh_scores.py`; decision D23.

**From polygons to a label raster.** The Kuro Siwo outlines are 47,677 flood polygons and 16,768 permanent-water polygons in Web Mercator. They are reprojected to latitude and longitude and burned into the same 10 m grid as the maps: a pixel gets a class if its centre lies inside a polygon. Classes: 0 dry, 1 permanent water, 2 flood; permanent water would win on overlap (there is none here). Inside the study area that gives 3,619.5 km² of flood and 1,016.2 km² of permanent water.

**Three scores, three questions.** *All water* asks the question the models were trained on (is this pixel water?). *Flood only* leaves out permanent-water pixels and asks whether flood is found. *New water* scores the change rule of section 8 against the flood. Every score pools the areas of true and false water over the whole study area, in km² on the ellipsoid.

**Why the intervals resample blocks.** Neighbouring pixels are not independent: a lake or a wrongly mapped field covers thousands of them. Resampling pixels would pretend there are 150 million independent tests and give an interval of almost zero width. Resampling 10 km blocks keeps neighbours together. All methods use the same draws, so the difference between two methods is measured on the same ground in every draw (paired). Floods are correlated over more than 10 km, so even these intervals are likely too narrow.

**Which image were the outlines drawn on?** The files do not say. A label drawn on one image should fit that image best, so every date was scored against the same outlines: every method fits 11 Sep best (all-water IoU 0.637 to 0.708, against 0.535 to 0.585 on 30 Aug). That is consistent with the 11 Sep pass, not proof of it.

**What the test shows** (`reports/sindh/scores.csv`, `score_differences.csv`, `label_crosstab.csv`).
- The U-Net is better than the strongest threshold on the Sindh flood, by a smaller margin than the +0.074 mean over the 11 training events: all-water IoU 0.699 against 0.669 for the Lee threshold, difference +0.030 (interval +0.011 to +0.051); flood only 0.691 against 0.652.
- Every method except Otsu maps more water than the experts outlined: the U-Net finds all but 19.9 km² of the outlined flood (recall 0.995 for flood only) but adds 1,591 km² that the experts call dry (precision 0.69 for flood only). Otsu on each scene is the most precise (0.817 for all water) and close to the best on IoU.
- Much of the threshold's false water lies on the dry strip along the western hills (`sindh_agreement_11sep.png`, by eye, not measured); the U-Net avoids most of it, which is the dry-ground failure of the training events, here reduced by the network.
- Subtracting the 26 May map makes every method worse, because much of the ground that was dark in May was flooded by September: for the U-Net, 703 km² of its May "water" lies inside the 11 Sep flood outlines and 692 km² on permanent water.

**Questions and short answers**
1. *Your U-Net has recall 0.995 but precision 0.69 on the flood. What would you do first?* Look at where the false water is (the agreement map): if it is dry, smooth ground, add such ground to training or use the before image; if it is along the flood edge, the experts may have drawn a tighter line than the radar sees, which is a label question, not a model one. Then check whether a higher probability threshold helps on held-out events, never on Sindh itself.
2. *Why is a bootstrap over pixels wrong here, and what does the block bootstrap still miss?* Pixels are spatially correlated, so treating them as independent shrinks the interval to almost nothing. Blocks keep correlation inside a block, but correlation between blocks (one flood spans hundreds of kilometres) is still ignored, so the interval is a lower bound on the real uncertainty.
3. *Change detection usually beats a single image for floods. Why did it lose here?* Because the before image is not clean: ground that is dark in May (wet fields, smooth soil, standing water) was later flooded, so subtracting it removes real flood. Change detection needs a before image whose "water" is reliable, or a softer rule such as a drop in backscatter rather than a change of class.

## 10. TerraMind: a pretrained transformer as the encoder

**Code:** `sarflood.models.TerraMindSegmenter` and `build_model`, `configs/terramind_v1_base.yaml`, `scripts/train_unet.py` (shared with the U-Net); tests in `tests/test_models.py`; decision D24.

**What the encoder does.** TerraMind's encoder is a vision transformer: it cuts the image into 16 x 16 pixel patches, turns each patch into a vector of 768 numbers (a token), adds a position code, and passes all tokens through 12 attention layers in which every token can look at every other one. A 512 x 512 chip gives 32 x 32 = 1,024 tokens. The model was pretrained by its authors on several sensors, Sentinel-1 among them; here only its Sentinel-1 GRD input is used. Built here it has 85.3 million parameters in the encoder and 100.9 million with the decoder (counted with `pretrained=False`).

**Different image sizes.** The position codes are fixed sine and cosine patterns defined for 224 x 224 pixels (14 x 14 patches) and interpolated to the actual grid (`encoder_embeddings.py` in TerraTorch 1.2.14), so 512-pixel chips and 1,152-pixel scene windows both work as long as the sides divide by 16.

**From tokens to a map.** A transformer keeps one resolution (1/16 of the image) in every layer, while a U-Net decoder wants a pyramid of feature maps. The neck takes the outputs of layers 2, 5, 8 and 11 (early layers keep more spatial detail, late layers more meaning), reshapes each from a list of tokens back into a 32 x 32 map, and learns upsampling to four scales; the U-Net decoder then works as in the ResNet model. The final layer gives one water logit per pixel.

**Why the same loop as the U-Net.** The question is whether the pretrained model maps unseen floods better, so the chips, folds, augmentation, loss, model selection and scoring are the same; only the network and the settings its authors recommend for it differ (learning rate 2e-5 instead of 3e-4, weight decay 0.01, its own standardisation). A pretrained transformer is fine-tuned with a much smaller learning rate so that the pretrained weights are adjusted, not overwritten.

**Why TerraMind's own standardisation.** The pretrained weights expect inputs scaled the way they were during pretraining (VV mean -12.599 dB, standard deviation 5.195; VH -20.293 and 5.890). Statistics fitted on each fold would shift every input slightly away from what the weights were trained on.

**Cost.** On the laptop CPU one forward pass took 2.2 s for a 512-pixel window and 14.7 s for a 1,152-pixel window: 5.1 times the pixels but 6.7 times the time, because attention compares every token with every other one (1,024 tokens against 5,184). The U-Net needed 4 to 5.5 s for the 1,152-pixel window.

**Questions and short answers**
1. *The model was pretrained on 224 x 224 images. How can it take 512 x 512 chips?* The patch embedding works on any 16 x 16 patch, and the fixed sine-cosine position codes are interpolated to the larger grid. What changes is the number of tokens (1,024 instead of 196) and the cost of attention, which grows with the square of that number.
2. *Why not fit the input statistics on your own training chips, as for the U-Net?* Because the first layer of a pretrained model has learned weights for inputs with the pretraining scale; feeding differently scaled inputs is a small domain shift on top of the real one. For a randomly initialised or ImageNet model the fold's own statistics are the natural choice.
3. *Why use several intermediate layers instead of only the last one?* Each layer keeps the same 1/16 resolution, but early layers stay closer to local texture and edges while late layers mix information over the whole chip; the decoder needs both to draw sharp, correct water edges.

**What the comparison showed** (`EXPERIMENTS.md` E4, `reports/comparison/paired_networks.csv`). On the 11 held-out events TerraMind scores a mean IoU of 0.568 against 0.579 for the U-Net: a difference of -0.011 with a bootstrap interval of -0.047 to +0.032, so no measurable difference, and 166 against 92 GPU minutes. It is better on only 2 events, but those are the two arid ones where every other method fails (Pakistan 2017 0.356 against 0.238, Somalia 0.394 against 0.265), and it trained much longer on them before early stopping. On the official split it reaches 0.655, 0.025 below the paper's 68.00 for the same model and input.

4. *Your pretrained transformer is no better than a U-Net on average. Was pretraining worth it?* Not on the mean over these 11 floods, at almost twice the compute. But the average hides where it helps: on the two arid events it is both more precise and finds more of the water (Pakistan 2017 precision 0.437 against 0.289 and recall 0.656 against 0.576; Somalia 0.643 against 0.506 and 0.505 against 0.358, `per_event.csv` of both runs). Whether that holds on a new flood is the question for the Sindh test, where the U-Net called 1,591 km² water that the experts marked dry.

**What the Sindh test showed** (`EXPERIMENTS.md` E7b and C1, `reports/sindh/score_differences.csv`, `tile_seams.csv`). It did hold, partly. On 11 Sep TerraMind called 1,223 km² of dry ground water against 1,591 km² for the U-Net, and before the monsoon (26 May) it called 1,236 km² water in all against 3,081 km². Paired with the U-Net on the same 10 km blocks, it is ahead by +0.024 IoU for flood only (interval +0.012 to +0.038) and +0.085 for new water against 26 May, but only +0.009 for all water (interval includes zero), because it also misses more real water. The gain is all in Dadu district. One flood, one image, one model per network: a measured result for this setup, not a general rule.

**Why the maps show tile borders.** The scene is cut into 1,024-pixel tiles, and each is predicted from a window 64 pixels larger on every side. For the U-Net that margin is enough: its convolutions see only a limited neighbourhood, so a pixel's answer hardly changes when the window moves. A transformer is different: every token attends to every other token in the window, so what lies 500 m away can change a pixel's answer. Across tile borders 2.4 to 4.4 % of TerraMind's neighbouring pixel pairs disagree, against 0.3 to 0.5 % across lines inside tiles; the U-Net and the thresholds show almost no difference.

5. *Your pretrained model beat the U-Net on Sindh. Can you say it is better?* For flood only and for new water, yes for this flood and this image, with paired intervals above zero. For all water, no: +0.009 with an interval that includes zero. And the gain is all in one of the two districts. I would say it is more cautious on dry, dark ground, which matches the two arid training events, and that this caution costs it some real water at the flood's edge.
6. *What would you change in the inference to remove the seams?* Overlapping windows (for example half a tile apart) with the predictions averaged, weighted towards each window's centre, or a much larger margin. Both cost more compute, which matters here: a TerraMind date already takes about 2 hours on a laptop CPU. I would first check how much the seams change the scores by re-running one date with overlap.

## 11. Checking the results: TU Wien's maps, the reference itself, and my own tools

**Code:** `scripts/compare_tuwien.py`, `plot_tuwien.py`, `plot_sindh_failures.py`, `check_lee_vs_snap.py`, `check_areas.py`, `check_tiling.py`, and the `offset` option of `sarflood.scene.tiles` (tested in `tests/test_scene.py`); `EXPERIMENTS.md` E8 and C2 to C5.

**Single image against change detection.** My three methods look at one image and ask "is this pixel water?". TU Wien's method, which runs operationally in Copernicus Global Flood Monitoring, asks "is this pixel darker than it normally is at this time of year?". For every pixel it fits a harmonic model to two years of VV backscatter (2019 and 2020): a mean plus seasonal sine and cosine terms, so a field that is always dark in May is expected to be dark in May. It then compares two likelihoods for the new value, one for water (from a fitted water backscatter distribution) and one for this pixel's normal land distribution, and calls flood where water is clearly more likely (Bayes' rule with an uninformed prior, and an uncertainty cut-off). Where land and water look the same to the radar, for example dry, smooth ground that is always dark, the method cannot decide, and it masks the pixel instead of guessing. (The settings are written in the tags of TU Wien's files, `DATA_CARD.md` section 4; the method is described in Roth et al. 2023.)

**What that buys.** On 11 Sep it scores 0.769 for flood only against 0.715 for TerraMind, my best method, a gap of -0.054 (paired interval -0.077 to -0.032). On the 64 % of the area it maps, it reaches 0.846. Its mask covers mostly the western dry belt, where 44 % of the threshold's false water lies, 30 % of the U-Net's and 22 % of TerraMind's (from the predicted areas and precision in `tuwien_scores.csv`). The rest of the gap is on ground that every method maps. So the information that helps most on this ground is history, not a bigger network: TerraMind's gain over the U-Net (+0.024) is less than half the gap to TU Wien. The price of the mask is that a user gets no answer on a third of the area.

**The reference is change-based too.** The Kuro Siwo experts drew on the flood image with two pre-flood images beside it. The failure cases show what that means: in the window where every method calls dry ground water, 96.5 % of those pixels were already dark on 26 May, and the experts marked that ground dry. A single-image method cannot know this; a method that sees the earlier images can.

**Do the tile seams matter?** Running TerraMind again on a grid moved by half a tile changes the class of 463 km² of pixels, 3.4 % of the area, yet the score moves by only +0.001, because the changes go both ways and cancel. Averaging the two grids helps a little (+0.004 to +0.006). So the seams are a cosmetic and local problem, not the reason for TerraMind's lead; a map for users should still average overlapping windows.

**Checking my own tools.** My Lee filter and SNAP's give the same numbers to below 0.000001 dB on a 2,048-pixel square (pass mark fixed before the run), so the filter in my pipeline is the one SNAP users know. The area of each district computed from pixels agrees with an equal-area projection within 0.013 %.

**Questions and short answers**
1. *TU Wien's maps beat all your models. What did you learn?* That the input matters more than the network here: knowing what each pixel normally looks like separates flood from ground that is always dark, which no single image can do. The next model should get that history as input, for example the pre-flood images or the pixel's normal backscatter as extra channels, and should be allowed to say "cannot tell".
2. *Is it fair to compare a method that may refuse to answer with ones that always answer?* Only if you report both views. Counting its masked pixels as "no flood" (what a user would read) it still wins, 0.769 against 0.715; on only the pixels it maps, it wins by more. A fair summary is: better where it answers, silent on a third of the area.
3. *How do you know the expert outlines were not made from TU Wien's maps?* I read how they were made: by hand on the radar images, starting from Copernicus EMS outlines where those existed; TU Wien and Global Flood Monitoring are not mentioned. Both still use pre-flood images, so they share a definition of flood that my methods do not.
4. *Your filter matched SNAP to six decimals. Why test at all?* Because a unit test only checks my code against my reading of SNAP's source; running SNAP itself checks the reading. I also added a control (SNAP's output against the raw input) to prove SNAP had really filtered: a check that cannot fail proves nothing.

## 12. A second reference on another date

**Code:** `scripts/download_cems.py`, `scripts/compare_cems.py`; `EXPERIMENTS.md` E9 and C6; scoring rule in `DECISIONS.md` D28.

**Why a second reference.** Every Sindh score so far rests on one set of outlines, drawn on radar images. The Copernicus Emergency Management Service mapped part of the same area (Larkana, 963.5 km²) on 30 Aug 2022 from SPOT-6/7 optical images: other people, another sensor, another date.

**First, check the scoring itself.** TU Wien's score against these outlines has been published (critical success index 80.2 %, the same quantity as IoU). My code gives 0.776 on the pixels TU Wien maps, 2.6 points lower, within the 5 points set as the mark. With its masked pixels counted as "no flood" it is 0.706, 9.6 points lower, outside the mark. The mark did not say in advance which version counts, so I report both (`reports/sindh/cems_check.csv`). If my rasterising or masking were badly wrong, this check would have failed.

**What came out.** On 30 Aug the order turns round: U-Net 0.776, TerraMind 0.750, Lee threshold 0.722, TU Wien 0.706 for flood only (`cems_scores.csv`). TU Wien loses mainly because its masked pixels count as "no flood"; on the pixels it maps it scores 0.776 against 0.794 for the U-Net and 0.770 for TerraMind.

**The control that limits the claim.** The same Larkana pixels, scored with the 11 Sep maps against the Kuro Siwo outlines, put TU Wien far ahead again (0.766 against 0.619 to 0.666, `cems_aoi_kurosiwo_scores.csv`). The 30 Aug maps scored against the same Kuro Siwo outlines also put TU Wien first, though every score is low (0.446 against 0.346 to 0.428), because those outlines fit the later image. So the order follows the reference more than the date. It does not prove the reference is the cause: on 30 Aug the outlines show less water than there was, which punishes the methods that map the most.

**Questions and short answers**
1. *Which method is best on this flood?* It depends on the date and the reference. On 11 Sep over the whole study area TU Wien's change detection is best; on 30 Aug around Larkana both networks are ahead. A single "best" would hide that.
2. *Why reproduce a published number before scoring your own maps?* It tests the whole scoring chain (projection, rasterising, masks, pooling) on a case where the answer is known. A pass does not prove every detail, but a miss would have shown a mistake.
3. *How would you separate the date from the reference?* Get an optical reference close to 11 Sep, or a radar-drawn one for 30 Aug, and score the same maps on the same pixels.

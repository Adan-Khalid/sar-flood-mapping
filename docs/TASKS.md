# Tasks

## Done

**Past floods**

- [x] Sen1Floods11 hand-labelled chips downloaded and checked (`reports/data/`)
- [x] Leave-one-event-out folds with a leakage test (`reports/splits/`)
- [x] Otsu threshold, tuned threshold, Lee filter and ellipsoid areas, each with tests (`reports/baselines/`, `reports/speckle/`)
- [x] U-Net on 11 held-out events, on the official split with three seeds, and with Lee-filtered input (`reports/unet/`, `reports/comparison/`)
- [x] TerraMind on 11 held-out events and on the official split (`reports/terramind/`)

**Sindh 2022**

- [x] Three scenes processed with SNAP on one shared grid (`reports/snap/`)
- [x] Water maps with settings saved and hashed before the first map (`reports/sindh/frozen_settings.json`)
- [x] Scores against the Kuro Siwo outlines, with block-bootstrap intervals (`reports/sindh/scores.csv`)
- [x] Comparison with TU Wien's maps and with the Copernicus EMS outlines (`reports/sindh/tuwien_*.csv`, `cems_*.csv`)
- [x] Checks: tile seams, a shifted tile grid, my Lee filter against SNAP's, areas three ways, failure cases picked by rule

## Open

- [ ] Compare SNAP and Earth Engine images of 30 Aug (histogram and mean difference in dB)
- [ ] Find out what the dark band on 26 May is, with a cloud-free optical image of late May 2022
- [ ] Confirm which image the Kuro Siwo outlines were drawn on
- [ ] More seeds for the held-out folds and the final models
- [ ] Give the network an image from before the flood, and test it on the same 11 events and on Sindh
- [ ] An optical reference near 11 Sep, or a radar-drawn one for 30 Aug, to separate the date from the reference
- [ ] The other six dates of the 2022 season

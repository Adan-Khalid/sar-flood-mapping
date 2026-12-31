# Sample: 10 km x 10 km of the Sindh flood, 11 September 2022

Used by `scripts/demo.py` and by the tests. The block was picked by rule, not by eye (`scripts/make_sample.py`): it lies inside the study area, at least 10 % of it is outlined water, and its scores are the closest to those of the whole study area. The record is in `sample.json`.

| File | Bands | Values |
| --- | --- | --- |
| `sindh_2022-09-11_radar.tif` | VV, VH | backscatter in dB x 100, 16-bit integers, -32768 = no data |
| `sindh_2022-09-11_maps.tif` | Lee threshold, U-Net, TerraMind | 0 dry, 1 water |
| `sindh_2022-09-11_outlines.tif` | expert outlines | 0 dry, 1 permanent water, 2 flood |

All files: 1,024 x 1,024 pixels of 10 m, WGS84 longitude and latitude.

**Credits.** Contains modified Copernicus Sentinel data 2022, processed with ESA SNAP. Outlines: Kuro Siwo (Bountos et al., NeurIPS 2024), from https://github.com/Orion-AI-Lab/KuroSiwo-annotations, MIT licence ([text](LICENSE-KuroSiwo.txt)). Details in [docs/DATA_CARD.md](../../docs/DATA_CARD.md), sections 2, 3 and 11.

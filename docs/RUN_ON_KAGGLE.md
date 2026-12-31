# Training the networks on Kaggle

The laptop has no NVIDIA GPU. A check run on its CPU took 80 to 123 seconds per epoch for only 16 training chips (`reports/unet/cpu_timing_check/`), so the full study (11 folds of about 370 chips) runs on a free Kaggle GPU instead. The account has 30 GPU hours a week (shown on the Kaggle settings page). The code is the same; only the place it runs changes.

## Once: account, code dataset

1. Kaggle account with a **verified phone number** (Settings, Phone verification). Without it, notebooks cannot use a GPU or the internet.
2. On the laptop, build the code bundle (no data, no models):
   ```powershell
   uv run python -I scripts/make_code_bundle.py
   ```
   It writes `dist/sar-flood-mapping-code.zip`.
3. On Kaggle: **Create**, **New Dataset**, upload `dist/sar-flood-mapping-code.zip`, title `sar-flood-mapping-code`, keep it **Private**, **Create**. Kaggle unpacks the zip.

No data is uploaded: the notebook downloads the Sen1Floods11 chips itself from the public bucket, so the dataset is never redistributed (`docs/DECISIONS.md`, D4 and D12).

## Each run: the notebook

1. **Create**, **New Notebook**, then **File**, **Import Notebook**, and choose `kaggle/train_unet.ipynb` from this repository.
2. Right panel: **Session options**: Accelerator **GPU**; Internet **on**. **Add Input**: your `sar-flood-mapping-code` dataset.
3. In the first code cell set `RUN` to a list of one or more runs; they run one after another in the same session:
   - `"timing"`: one fold (Bolivia), to see how long a fold takes on this GPU.
   - `"loeo"`: all 11 folds, each flood event left out in turn (about 1.5 GPU hours on a T4).
   - `"official"`: the official split, only for comparison with published numbers (about 10 minutes).
   - `"final"`: the two models used on the Sindh 2022 scenes (all 11 events, and all but Pakistan 2017).
   - `"lee"`: all 11 folds again with every chip Lee-filtered first (the speckle-filter experiment).
   - `"seeds"`: the official split again with seeds 1 and 2.
   - TerraMind (1.0 base, Sentinel-1 only, `configs/terramind_v1_base.yaml`): `"tm_timing"`, `"tm_official"` (to compare with the TerraMind paper), `"tm_loeo"` and `"tm_final"`. The notebook installs TerraTorch 1.2.14 and downloads the pretrained weights (1.5 GB, Apache-2.0, from Hugging Face) only when one of these is in `RUN`, and builds the model once before the data download, so a broken install stops the run within minutes. Only the final TerraMind models are saved (about 400 MB each); the other runs keep their scores and training curves only.
   Output folders are named in the notebook's `PLAN` table, for example `reports/unet/unet_resnet34_lee_loeo` or `reports/terramind/terramind_v1_base_loeo`.
4. For a quick check (`"timing"`), run the cells one by one and look at the GPU line first. For the long runs (`"loeo"`, `"official"`), use **Save Version**, **Save & Run All (Commit)**, Advanced Settings **Run with GPU**: it runs in the background, the browser can be closed, and the results stay in that version's **Output** tab.
5. The last cell writes two zips to `/kaggle/working`: `reports_<RUN>.zip` (tables, training curves, run information; small) and `models_<RUN>.zip` (model weights; large; only if a run saved weights). Runs before 19 Nov named them `unet_reports_<RUN>.zip` and `unet_models_<RUN>.zip`. The training script writes its tables after every fold, so a session that runs out of time keeps the folds it finished. It also deletes the downloaded chips so Kaggle does not keep a copy. Stop any interactive (draft) session when it is not needed: it uses GPU hours even when idle.

Back on the laptop, unzip the results into the repository folder. `reports/unet/` goes into git; `models/` stays out (`.gitignore`, D4). Each run's weights are in `models/<run>/`, the same name as its `reports/unet/<run>/` folder (D19). Runs made before 17 Nov saved weights by config name instead (`models/unet_resnet34/`, `models/unet_resnet34_lee/`); check the seed stored in each file before moving it into its run folder.

Kaggle's Output tab lists at most 500 files. Runs made before the notebook change on 16 Nov also kept the 1,789 downloaded chips in the output, which pushed the result files out of that list; for those runs download the single zip `unet_results_<RUN>.zip` instead (`docs/DECISIONS.md`, D15).

## Updating the code on Kaggle

After changing the code:

1. Rebuild the bundle: `uv run python -I scripts/make_code_bundle.py`.
2. Open the `sar-flood-mapping-code` dataset on Kaggle, open the menu (three dots), choose **New version**, drop the new zip in, confirm **Replace files**, and **Create**.
3. If `kaggle/train_unet.ipynb` changed too: in the notebook editor, **File**, **Import Notebook**, drop the file in, **Import** (it replaces all cells).
4. The notebook does **not** switch to the new dataset version by itself: in the editor's right panel (Input, under DATASETS) click the **update** icon next to `sar-flood-mapping-code` and confirm **Update**. Check the new files are listed (for example `configs/terramind_v1_base.yaml`).
5. **Save Version**: version name at most 50 characters, **Save & Run All (Commit)**, Advanced Settings **Run with GPU for this session**, **Save**.

## If a session runs out of time

A Kaggle session lasts at most 12 hours. To split the 11 folds over several sessions, change the training cell to pass a list of events instead, for example `--folds Bolivia,Ghana,India`. Each fold writes its own `history_<fold>.csv` and checkpoint.

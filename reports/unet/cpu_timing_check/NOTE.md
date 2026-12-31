# CPU timing check (not a result)

Run on the laptop CPU (Intel i7-10610U, 4 threads) on 15 Nov 2026 to check that the whole training pipeline runs end to end and to time it:

    uv run python -I scripts/train_unet.py --config configs/unet_resnet34.yaml --folds Bolivia --max-train-chips 16 --epochs 2 --num-workers 0

Only 16 training chips and 2 epochs, so the IoU in these files means nothing about the method. What it shows: each epoch (16 training chips plus 63 validation chips) took 80 to 123 seconds on this CPU (`history_Bolivia.csv`), so the full study runs on a GPU (`docs/RUN_ON_KAGGLE.md`).

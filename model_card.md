# Greenscape Model Card

## Model Details
- **Architecture:** `segmentation_models_pytorch.Unet` with `resnet34` encoder (`in_channels=3`, `classes=6`) via `src/greenscape/model.py`.
- **Checkpoint:** `outputs/checkpoints/best_unet.pt` (trained on `essbare_Stadt` with `--loss ce_dice`, `3` epochs, `batch-size 2`, `lr 5e-4`, `32` positive patches; intended for hosting in a private Hugging Face model repository for DSN GeoAI Challenge submission).
- **Input & Output:** Accepts 3-band `uint8` RGB GeoTIFF orthomosaics (`scripts/run_infer.py`) and exports georeferenced vector polygons (`.geojson` / `.gpkg`) in the input CRS with `class_id`, `class_name`, `area_m2`, and `geometry`.

## Intended Use & Limitations
- **Intended Use:** Vegetation-focused LULC semantic segmentation and polygon extraction on high-resolution RGB UAV/drone orthomosaics.
- **Limitations:** Trained on a single orthomosaic pair (`RGB_2022-05-10 gardens_munich essbare_Stadt.tif` and its label mask) on CPU; classes `0`, `1` (`tree_canopy`), and `5` (`water`) have `0` labeled pixels in that mask, and minority classes like `shrub_scrub` (`c2`) have limited sample counts (`1,451` pixels). Cross-location generalization requires multi-garden out-of-sample evaluation.

## Training & Evaluation Notes
- **Loss & Ignore Index:** Supports `ce` (cross-entropy with `ignore_index=255`) and `ce_dice` (combined cross-entropy and soft Dice over valid pixels `target != 255`) using `configs/taxonomy.yaml` (`0..5`).
- **Validation Support:** `scripts/train.py` supports `--val-rgb` and `--val-labels` with per-class IoU and mIoU logging across classes `0..5`.

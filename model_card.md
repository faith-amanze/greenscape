# Greenscape Model Card

## Model Details
- **Architecture:** `segmentation_models_pytorch.Unet` with `resnet34` encoder (`in_channels=3`, `classes=6`) via `src/greenscape/model.py`.
- **Checkpoint:** `outputs/checkpoints/best_unet.pt` (staged locally in `outputs/checkpoints/` and intended for hosting in a private Hugging Face model repository for challenge submission).
- **Input & Output:** Accepts 3-band `uint8` RGB GeoTIFF orthomosaics (`scripts/run_infer.py`) and exports vector polygons (`.geojson` / `.gpkg`) in the input CRS with `class_id`, `class_name`, `area_m2`, and `geometry`.

## Intended Use & Limitations
- **Intended Use:** Vegetation-focused LULC semantic segmentation and polygon extraction on high-resolution RGB drone/UAV orthomosaics.
- **Limitations:** Trained on a single orthomosaic pair (`RGB_2022-05-10 gardens_munich essbare_Stadt.tif` and its label mask) on CPU; classes `0`, `1` (`tree_canopy`), and `5` (`water`) have `0` labeled pixels in that mask, and minority classes like `shrub_scrub` (`c2`) have sparse coverage. Cross-location generalization requires out-of-sample multi-garden evaluation.

## Training & Evaluation Notes
- **Loss & Ignore Index:** Cross-entropy loss with `ignore_index=255` and taxonomy remapping (`0..5`) in `configs/taxonomy.yaml`.
- **Validation Support:** `scripts/train.py` supports `--val-rgb` and `--val-labels` with per-class IoU and mIoU logging across classes `0..5`.

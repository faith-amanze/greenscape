# Greenscape Technical Report

## 1. Overview & Challenge Alignment
Greenscape is a Python-based semantic segmentation and vector polygon export pipeline for high-resolution RGB drone/UAV orthomosaics (GeoTIFF), built for the DSN GeoAI Challenge with a focus on vegetation land-use/land-cover (LULC) differentiation and geospatial vector output (`.geojson` / `.gpkg`).

## 2. Dataset, Licensing & Spatial Audit
- **Primary dataset:** Urban Garden Ground Covers Dataset (Munich UAV RGB orthomosaics and ground-cover masks, openly licensed under CC BY 4.0; see dataset record and attribution metadata).
- **Staged orthomosaic pair:** `RGB_2022-05-10 gardens_munich essbare_Stadt.tif` (`4374 x 4330` pixels, 3-band `uint8`, `EPSG:25832`, resolution ~`0.007866 m/px`, covering ~`34.41 m x 34.06 m` / `1,171.98 m²`, `NoData: None`) paired with `RGB_2022-05-10 gardens_munich essbare_Stadt_Labelled.tif` (`4374 x 4330`, 1-band `uint8`, aligned CRS and dimensions).
- **Label distribution (`essbare_Stadt_Labelled.tif`):** Out of `18,939,420` pixels (`4,330 x 4,374`), `142,163` pixels map to target classes (`c2` `shrub_scrub`: `1,451` px; `c3` `grass_herbaceous`: `20,001` px; `c4` `bare_soil_impervious`: `120,711` px) and `18,797,257` pixels map to ignore index `255`, while classes `0` (`background_other`), `1` (`tree_canopy`), and `5` (`water`) have `0` mapped pixels in this orthomosaic.

## 3. Preprocessing, Augmentation & Taxonomy (`configs/taxonomy.yaml`)
- Defines 6 target classes (`0..5`) and `ignore_index: 255`:
  - `0`: `background_other` (non-vegetation)
  - `1`: `tree_canopy` (vegetation)
  - `2`: `shrub_scrub` (vegetation)
  - `3`: `grass_herbaceous` (vegetation)
  - `4`: `bare_soil_impervious` (non-vegetation)
  - `5`: `water` (non-vegetation)
- `src/greenscape/dataset.py` (`PositivePatchOrthomosaicDataset`) samples `512 x 512` patches centered on labeled pixels (`mask > 0`), remaps labels via `configs/taxonomy.yaml` (`0..5` or `255`), applies random 90-degree rotations and horizontal/vertical flips when `augment=True`, and normalizes RGB channels with ImageNet mean/std.

## 4. Model Architecture & Selection Rationale
- **Architecture:** U-Net (`segmentation_models_pytorch.Unet`) with a `resnet34` encoder (`in_channels=3`, `classes=6`) via `src/greenscape/model.py` (`build_segmentation_model`).
- **Rationale:** A pretrained ResNet-34 U-Net provides strong multi-scale visual representations from RGB drone imagery while keeping memory and CPU training/inference fast and modular.

## 5. Training, Loss & Vector Inference
- **Training CLI (`scripts/train.py`):** Supports `--rgb`, `--labels`, `--val-rgb`, `--val-labels`, and `--loss` (`ce` cross-entropy or `ce_dice` combining cross-entropy and soft Dice over valid pixels while ignoring `255`), logging loss, per-class IoU, and mIoU across `0..5` and saving `outputs/checkpoints/best_unet.pt`.
- **Training runs on `essbare_Stadt` (`32` patches, `batch-size 2`, `lr 5e-4`, CPU):**
  - 5-epoch `ce` baseline: loss dropped from `1.0352` to `0.0797` with peak `train_mIoU` of `0.3251` at Epoch 4 (`c2: 0.047`, `c3: 0.918`, `c4: 0.985`).
  - 3-epoch `ce_dice` run: reached `train_loss: 0.4259` and `train_mIoU: 0.3244` at Epoch 3 (`c2: 0.099`, `c3: 0.874`, `c4: 0.973`), improving `shrub_scrub` (`c2`) IoU.
- **Inference & vectorization (`scripts/run_infer.py`):** Runs windowed inference (`--tile-size 1024 --overlap 64 --batch-size 2`) preserving CRS (`EPSG:25832`) and transform, filtering polygons with `--min-area-m2 1.0`, simplifying geometry with `--simplify-m 0.1`, and exporting `outputs/essbare_stadt_final.geojson` (`10` polygons: `9` `grass_herbaceous` patches from ~`1.22 m²` to ~`3.03 m²` and `1` `bare_soil_impervious` polygon of ~`1,143.96 m²`).

## 6. Limitations & Future Work
- **Single-site scope & class coverage:** Current training and validation smoke tests used `essbare_Stadt` (`1.26 GB` free on `C:` constrained staging additional garden pairs). Multi-garden spatial splits in `data/splits/`, out-of-sample `--val-rgb` / `--val-labels` evaluation, and data covering classes `0`, `1` (`tree_canopy`), and `5` (`water`) are prioritized as next steps.

# Greenscape Technical Report

## 1. Overview & Challenge Alignment
Greenscape is a Python-based land-use/land-cover (LULC) semantic segmentation and vector polygon export pipeline for high-resolution RGB drone/UAV orthomosaics (GeoTIFF), designed with a vegetation-focused class taxonomy (`configs/taxonomy.yaml`) and geospatial vector output (`.geojson` / `.gpkg`).

## 2. Dataset, Licensing & Spatial Audit
- **Primary dataset:** Urban Garden Ground Covers Dataset (Munich UAV RGB orthomosaics and ground-cover masks, openly licensed under CC BY 4.0; see dataset record and attribution metadata).
- **Staged orthomosaic pair:** `RGB_2022-05-10 gardens_munich essbare_Stadt.tif` (`4374 x 4330` pixels, 3-band `uint8`, `EPSG:25832`, resolution ~`0.007866 m/px`, bounds covering ~`34.41 m x 34.06 m` / `1,171.98 m²`, `NoData: None`) paired with `RGB_2022-05-10 gardens_munich essbare_Stadt_Labelled.tif` (`4374 x 4330`, 1-band `uint8`, aligned CRS and dimensions).
- **Label & taxonomy distribution (`essbare_Stadt_Labelled.tif`):** `142,163` pixels map to target classes (`c2`, `c3`, `c4`) and `18,797,257` pixels map to ignore index `255`, while target classes `0` (`background_other`), `1` (`tree_canopy`), and `5` (`water`) have `0` mapped pixels in this orthomosaic.

## 3. Preprocessing & Taxonomy Mapping (`configs/taxonomy.yaml`)
- Defines 6 target classes (`0..5`) and `ignore_index: 255`:
  - `0`: `background_other` (non-vegetation)
  - `1`: `tree_canopy` (vegetation)
  - `2`: `shrub_scrub` (vegetation)
  - `3`: `grass_herbaceous` (vegetation)
  - `4`: `bare_soil_impervious` (non-vegetation)
  - `5`: `water` (non-vegetation)
- `src/greenscape/dataset.py` samples patches from aligned RGB and label rasters and remaps raw labels to `0..5` or `255` so unmapped/background pixels are ignored in loss computation.

## 4. Model Architecture & Selection Rationale
- **Architecture:** U-Net (`segmentation_models_pytorch.Unet`) with a `resnet34` encoder (`in_channels=3`, `classes=6`) constructed via `src/greenscape/model.py`.
- **Rationale:** Pretrained ResNet-34 encoder weights provide transferable visual representations for high-resolution RGB drone imagery while keeping training and CPU/GPU inference fast and modular.

## 5. Training, Validation & Vector Inference
- **Training CLI (`scripts/train.py`):** Supports `--rgb`, `--labels`, `--val-rgb`, and `--val-labels`, tracking loss, per-class IoU, and mIoU over classes `0..5` while ignoring `255` in loss and saving `outputs/checkpoints/best_unet.pt`.
- **5-epoch `essbare_Stadt` run (`32` patches, `batch-size 2`, `lr 5e-4`, CPU):** Loss decreased from `1.0352` (Epoch 1) to `0.0797` (Epoch 5), with peak `train_mIoU` of `0.3251` at Epoch 4 (`c3: 0.918`, `c4: 0.985`, `c2: 0.047`; `c0`, `c1`, `c5` at `0.000`).
- **Inference & vectorization (`scripts/run_infer.py`):** Runs windowed inference preserving CRS (`EPSG:25832`) and spatial transform, exporting vector polygons to `outputs/essbare_stadt_final.geojson` (`1` polygon `bare_soil_impervious`, `area_m2` ~`1,171.98 m²`, `607` bytes under `--tile-size 1024 --overlap 64 --batch-size 2 --min-area-m2 1.0 --simplify-m 0.1`).

## 6. Limitations & Future Work
- **Single-site scope & class imbalance:** Current training and `--val-rgb` / `--val-labels` smoke testing used `essbare_Stadt` (`~1.57 GB` free on `C:` constrained staging of additional garden pairs). Multi-garden spatial splits in `data/splits/`, out-of-sample validation, and class-balancing strategies (such as class weights, focal/Dice loss, and broader multi-class training data) are planned as next steps.

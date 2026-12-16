# Greenscape Technical Report

## Pipeline & Architecture

- Vegetation-focused LULC semantic segmentation pipeline converting RGB GeoTIFF orthomosaics into vector polygons (.geojson / .gpkg) while preserving CRS and spatial transforms.
- Source-to-target label remapping in configs/taxonomy.yaml maps source classes into target classes 0..5 with ignore_index 255.

## Data & Spatial Splits

- Primary orthomosaic pair: essbare_Stadt RGB GeoTIFF and labelled GeoTIFF under data/raw/ (gitignored).
- Planned spatial splits: group train/val/test patches by orthomosaic, flight, or geographic block (with held-out regions/sites) rather than random patches to avoid spatial leakage.

## Training & Vector Inference

- Checkpoint: outputs/checkpoints/best_unet.pt (gitignored).
- Windowed inference via scripts/run_infer.py using --tile-size 1024, --overlap 64, --batch-size 2, --min-area-m2 1.0, and --simplify-m 0.1 produces 6 vector polygons in outputs/essbare_stadt_final.geojson.

## Planned Extensions

- Add spatially grouped splits and out-of-sample validation (--val-rgb / --val-labels) as additional orthomosaic pairs and C: disk headroom permit.
- Track per-class IoU/F1 across vegetation and non-vegetation classes while ignoring 255 in loss.
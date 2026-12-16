# Greenscape Technical Report

## Dataset & Audit

- Primary orthomosaic pair: essbare_Stadt RGB GeoTIFF and labelled GeoTIFF in data/raw/ (gitignored).
- Label remapping in configs/taxonomy.yaml maps raw values into target classes 0..5 with 255 as ignore_index.

## Model & Inference

- Checkpoint: outputs/checkpoints/best_unet.pt (gitignored).
- Windowed inference via scripts/run_infer.py with --tile-size 1024, --overlap 64, --batch-size 2, --min-area-m2 1.0, and --simplify-m 0.1 produces 6 vector polygons in outputs/essbare_stadt_final.geojson.

## Future Work

- Add spatially grouped train/val/test splits and out-of-sample validation (--val-rgb / --val-labels) as additional orthomosaic pairs and C: disk headroom permit.
- Track per-class IoU/F1 across target classes while ignoring index 255 in loss.

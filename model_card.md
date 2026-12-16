# Greenscape Model Card

## Model Details

- Architecture: U-Net with encoder (default resnet34) built via src/greenscape/model.py.
- Output classes: 6 target classes (0..5) defined in configs/taxonomy.yaml with ignore_index 255 in training loss.
- Checkpoint: outputs/checkpoints/best_unet.pt (local/gitignored).

## Data & Limitations

- Primary audited raster: essbare_Stadt RGB and _Labelled GeoTIFFs in data/raw/ (gitignored).
- In essbare_Stadt_Labelled.tif, 142,163 pixels map to target classes (c2, c3, c4) while 18,797,257 pixels map to 255; classes c0, c1, and c5 had 0 pixels in that mask.
- Out-of-sample validation across additional gardens/flights is needed to measure generalization beyond essbare_Stadt.

## Intended Use & Workflow Notes

- Designed for vegetation-focused LULC semantic segmentation and vector polygon export (.geojson / .gpkg) via scripts/run_infer.py.
- Keep training and inference entrypoints modular for Hugging Face and ZenML/STAC integration.

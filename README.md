# Greenscape

Vegetation-focused land-use / land-cover (LULC) semantic segmentation pipeline for RGB GeoTIFF orthomosaics and vector polygon export (.geojson / .gpkg).

## Project Structure

- configs/taxonomy.yaml - Label remapping, ignore_index (255), and target classes (0..5)
- src/greenscape/ - Dataset loading, model construction, GeoTIFF auditing, windowed inference, and polygon vectorization
- scripts/train.py - Training entrypoint using sampled patches and remapped labels
- scripts/run_infer.py - Windowed RGB GeoTIFF inference and vector export CLI
- data/ - Raw inputs (data/raw/, gitignored) and spatial splits (data/splits/)
- outputs/ - Checkpoints and exported GeoJSON/GPKG layers (gitignored)

## Quickstart Inference

Set-Location -Path C:\Users\faith\greenscape
$env:PYTHONPATH = "src"
C:\Users\faith\AppData\Local\Python\pythoncore-3.14-64\python.exe scripts\run_infer.py --tif "data\raw\RGB_2022-05-10 gardens_munich essbare_Stadt.tif" --checkpoint "outputs\checkpoints\best_unet.pt" --out "outputs\essbare_stadt_final.geojson" --tile-size 1024 --overlap 64 --batch-size 2 --min-area-m2 1.0 --simplify-m 0.1

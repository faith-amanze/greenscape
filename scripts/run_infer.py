import argparse
from pathlib import Path
import sys
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from greenscape.infer import predict_geotiff_to_mask
from greenscape.model import build_segmentation_model
from greenscape.vectorize import load_class_names, mask_to_polygons, save_polygons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RGB GeoTIFF segmentation and export vector polygons."
    )
    parser.add_argument("--tif", required=True, help="Path to input RGB GeoTIFF")
    parser.add_argument(
        "--out",
        default="outputs/pred_polygons.geojson",
        help="Output vector path (.geojson or .gpkg)",
    )
    parser.add_argument(
        "--taxonomy",
        default="configs/taxonomy.yaml",
        help="Path to taxonomy YAML config",
    )
    parser.add_argument("--encoder", default="resnet34", help="SMP encoder name")
    parser.add_argument(
        "--weights",
        default="imagenet",
        help="Pretrained encoder weights (e.g. 'imagenet' or 'none')",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional path to fine-tuned model weights (.pt/.pth)",
    )
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--min-area-m2", type=float, default=1.0)
    parser.add_argument("--simplify-m", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = load_class_names(args.taxonomy)
    num_classes = max(class_names.keys(), default=0) + 1
    encoder_weights = None if str(args.weights).lower() == "none" else args.weights

    model = build_segmentation_model(
        num_classes=num_classes,
        encoder_name=args.encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    pred_mask, transform, crs = predict_geotiff_to_mask(
        tif_path=args.tif,
        model=model,
        num_classes=num_classes,
        device=device,
        tile_size=args.tile_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
    )

    gdf = mask_to_polygons(
        pred_mask=pred_mask,
        transform=transform,
        crs=crs,
        class_names=class_names,
        min_area_m2=args.min_area_m2,
        simplify_tolerance_m=args.simplify_m,
    )

    out_path = save_polygons(gdf, args.out)
    print(f"Device used:      {device}")
    print(f"Mask shape:       {pred_mask.shape}")
    print(f"Polygons written: {len(gdf)} -> {out_path}")


if __name__ == "__main__":
    main()

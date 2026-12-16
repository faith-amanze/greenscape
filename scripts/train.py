from __future__ import annotations

import argparse
from pathlib import Path
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from greenscape.dataset import PositivePatchOrthomosaicDataset
from greenscape.model import build_segmentation_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train U-Net on paired RGB + _Labelled GeoTIFFs.")
    p.add_argument("--rgb", nargs="+", required=True, help="One or more RGB GeoTIFF paths.")
    p.add_argument("--labels", nargs="+", required=True, help="Matching _Labelled GeoTIFF paths.")
    p.add_argument("--taxonomy", default="configs/taxonomy.yaml", help="Path to taxonomy YAML.")
    p.add_argument("--encoder", default="resnet34", help="SMP encoder name.")
    p.add_argument("--weights", default="imagenet", help="Pretrained encoder weights or 'none'.")
    p.add_argument("--patch-size", type=int, default=512, help="Patch height/width.")
    p.add_argument("--samples-per-pair", type=int, default=32, help="Positive patches per RGB/label pair.")
    p.add_argument("--batch-size", type=int, default=2, help="Training batch size.")
    p.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    p.add_argument("--num-classes", type=int, default=6, help="Number of target classes.")
    p.add_argument("--save-dir", default="outputs/checkpoints", help="Checkpoint output directory.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.rgb) != len(args.labels):
        raise ValueError("--rgb and --labels must have the same number of files.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = list(zip(args.rgb, args.labels))
    dataset = PositivePatchOrthomosaicDataset(
        pairs=pairs,
        taxonomy_path=args.taxonomy,
        patch_size=args.patch_size,
        samples_per_pair=args.samples_per_pair,
        augment=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    encoder_weights = None if str(args.weights).lower() == "none" else args.weights
    model = build_segmentation_model(
        num_classes=args.num_classes,
        encoder_name=args.encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        checkpoint_path=None,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Patches: {len(dataset)} | Epochs: {args.epochs}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        avg_loss = running_loss / max(steps, 1)
        ckpt_path = save_dir / f"unet_epoch{epoch}.pt"
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "loss": avg_loss}, ckpt_path)
        print(f"Epoch {epoch}/{args.epochs} - loss: {avg_loss:.4f} - saved: {ckpt_path}")


if __name__ == "__main__":
    main()

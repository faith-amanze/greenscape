from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from greenscape.dataset import PositivePatchOrthomosaicDataset
from greenscape.model import build_segmentation_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train U-Net with validation loss and per-class IoU.")
    p.add_argument("--rgb", nargs="+", required=True, help="Training RGB GeoTIFF paths.")
    p.add_argument("--labels", nargs="+", required=True, help="Matching training _Labelled GeoTIFF paths.")
    p.add_argument("--val-rgb", nargs="*", default=[], help="Optional validation RGB GeoTIFF paths.")
    p.add_argument("--val-labels", nargs="*", default=[], help="Optional validation _Labelled GeoTIFF paths.")
    p.add_argument("--taxonomy", default="configs/taxonomy.yaml", help="Path to taxonomy YAML.")
    p.add_argument("--encoder", default="resnet34", help="SMP encoder name.")
    p.add_argument("--weights", default="imagenet", help="Pretrained encoder weights or 'none'.")
    p.add_argument("--loss", choices=["ce", "ce_dice"], default="ce", help="Loss function ('ce' or 'ce_dice').")
    p.add_argument("--patch-size", type=int, default=512, help="Patch height/width.")
    p.add_argument("--samples-per-pair", type=int, default=32, help="Positive patches per RGB/label pair.")
    p.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    p.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=5e-4, help="Learning rate.")
    p.add_argument("--num-classes", type=int, default=6, help="Number of target classes.")
    p.add_argument("--save-dir", default="outputs/checkpoints", help="Checkpoint output directory.")
    p.add_argument("--save-every-epoch", action="store_true", help="Also save unet_epochN.pt each epoch.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p.parse_args()


def compute_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    ce_criterion: nn.Module,
    loss_type: str,
    num_classes: int,
    ignore_index: int = 255,
    smooth: float = 1.0,
) -> torch.Tensor:
    ce = ce_criterion(logits, target)
    if loss_type == "ce":
        return ce

    valid = target != ignore_index
    if not torch.any(valid):
        return ce

    probs = F.softmax(logits, dim=1)
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    valid_mask = valid.unsqueeze(1).float()

    probs_valid = probs * valid_mask
    target_valid = one_hot * valid_mask

    dims = (0, 2, 3)
    inter = torch.sum(probs_valid * target_valid, dim=dims)
    denom = torch.sum(probs_valid + target_valid, dim=dims)
    dice_per_class = (2.0 * inter + smooth) / (denom + smooth)
    dice_loss = 1.0 - dice_per_class.mean()
    return 0.5 * ce + 0.5 * dice_loss


def compute_iou_stats(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
    inter: np.ndarray | None = None,
    union: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if inter is None:
        inter = np.zeros(num_classes, dtype=np.float64)
    if union is None:
        union = np.zeros(num_classes, dtype=np.float64)

    valid = target != ignore_index
    p = pred[valid]
    t = target[valid]
    for c in range(num_classes):
        p_c = p == c
        t_c = t == c
        inter[c] += np.logical_and(p_c, t_c).sum()
        union[c] += np.logical_or(p_c, t_c).sum()
    return inter, union


def summarize_iou(inter: np.ndarray, union: np.ndarray) -> tuple[list[float], float]:
    ious: list[float] = []
    present_ious: list[float] = []
    for c in range(len(inter)):
        if union[c] > 0:
            val = float(inter[c] / union[c])
            ious.append(val)
            present_ious.append(val)
        else:
            ious.append(float("nan"))
    miou = float(np.mean(present_ious)) if present_ious else 0.0
    return ious, miou

def compute_dice_stats(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    ignore_index: int = 255,
    inter: np.ndarray | None = None,
    pred_sum: np.ndarray | None = None,
    target_sum: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if inter is None:
        inter = np.zeros(num_classes, dtype=np.float64)
    if pred_sum is None:
        pred_sum = np.zeros(num_classes, dtype=np.float64)
    if target_sum is None:
        target_sum = np.zeros(num_classes, dtype=np.float64)

    valid = target != ignore_index
    pr = pred[valid]
    tg = target[valid]
    for c in range(num_classes):
        p_c = pr == c
        t_c = tg == c
        inter[c] += np.logical_and(p_c, t_c).sum()
        pred_sum[c] += p_c.sum()
        target_sum[c] += t_c.sum()
    return inter, pred_sum, target_sum


def summarize_dice(
    inter: np.ndarray,
    pred_sum: np.ndarray,
    target_sum: np.ndarray,
) -> tuple[list[float], float]:
    dices: list[float] = []
    present_dices: list[float] = []
    for c in range(len(inter)):
        denom = pred_sum[c] + target_sum[c]
        if denom > 0:
            val = float((2.0 * inter[c]) / denom)
            dices.append(val)
            if target_sum[c] > 0:
                present_dices.append(val)
        else:
            dices.append(float("nan"))
    mean_dice = float(np.mean(present_dices)) if present_dices else 0.0
    return dices, mean_dice


def main() -> None:
    args = parse_args()
    if len(args.rgb) != len(args.labels):
        raise ValueError("--rgb and --labels must have the same number of files.")
    if len(args.val_rgb) != len(args.val_labels):
        raise ValueError("--val-rgb and --val-labels must have the same number of files.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = PositivePatchOrthomosaicDataset(
        pairs=list(zip(args.rgb, args.labels)),
        taxonomy_path=args.taxonomy,
        patch_size=args.patch_size,
        samples_per_pair=args.samples_per_pair,
        augment=True,
        seed=args.seed,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    val_loader = None
    if args.val_rgb:
        val_dataset = PositivePatchOrthomosaicDataset(
            pairs=list(zip(args.val_rgb, args.val_labels)),
            taxonomy_path=args.taxonomy,
            patch_size=args.patch_size,
            samples_per_pair=max(8, args.samples_per_pair // 2),
            augment=False,
            seed=args.seed + 100,
        )
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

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
    best_metric = float("-inf")
    best_loss = float("inf")

    print(f"Device: {device} | Train patches: {len(train_dataset)} | Epochs: {args.epochs} | Loss: {args.loss}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_steps = 0
        train_inter = np.zeros(args.num_classes, dtype=np.float64)
        train_union = np.zeros(args.num_classes, dtype=np.float64)

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = compute_loss(logits, y, criterion, args.loss, args.num_classes, ignore_index=255)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item())
            train_steps += 1
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            compute_iou_stats(preds, y.detach().cpu().numpy(), args.num_classes, 255, train_inter, train_union)

        avg_train_loss = train_loss / max(train_steps, 1)
        train_ious, train_miou = summarize_iou(train_inter, train_union)
        train_iou_str = ", ".join(f"c{i}:{v:.3f}" for i, v in enumerate(train_ious) if not np.isnan(v))

        msg = (
            f"Epoch {epoch}/{args.epochs} - train_loss: {avg_train_loss:.4f} "
            f"- train_mIoU: {train_miou:.4f} [{train_iou_str}]"
        )

        score_for_best = -avg_train_loss
        val_miou = None
        avg_val_loss = None
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_steps = 0
            val_inter = np.zeros(args.num_classes, dtype=np.float64)
            val_union = np.zeros(args.num_classes, dtype=np.float64)
            val_dice_inter = np.zeros(args.num_classes, dtype=np.float64)
            val_pred_sum = np.zeros(args.num_classes, dtype=np.float64)
            val_target_sum = np.zeros(args.num_classes, dtype=np.float64)
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    y = y.to(device)
                    logits = model(x)
                    loss = compute_loss(logits, y, criterion, args.loss, args.num_classes, ignore_index=255)
                    val_loss += float(loss.item())
                    val_steps += 1
                    preds = logits.argmax(dim=1).cpu().numpy()
                    compute_iou_stats(preds, y.cpu().numpy(), args.num_classes, 255, val_inter, val_union)
                    compute_dice_stats(preds, y.cpu().numpy(), args.num_classes, 255, val_dice_inter, val_pred_sum, val_target_sum)

            avg_val_loss = val_loss / max(val_steps, 1)
            val_ious, val_miou = summarize_iou(val_inter, val_union)
            val_iou_str = ", ".join(f"c{i}:{v:.3f}" for i, v in enumerate(val_ious) if not np.isnan(v))
            val_dices, val_mean_dice = summarize_dice(val_dice_inter, val_pred_sum, val_target_sum)
            val_dice_str = ", ".join(f"c{i}:{v:.3f}" for i, v in enumerate(val_dices) if not np.isnan(v))
            msg += f" - val_loss: {avg_val_loss:.4f} - val_mIoU: {val_miou:.4f} [{val_iou_str}] - val_dice: {val_mean_dice:.4f} [{val_dice_str}]"
            score_for_best = val_miou

        print(msg)

        if args.save_every_epoch:
            epoch_ckpt = save_dir / f"unet_epoch{epoch}.pt"
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "train_loss": avg_train_loss},
                epoch_ckpt,
            )

        improved = (score_for_best > best_metric) if val_loader is not None else (avg_train_loss < best_loss)
        if improved:
            best_metric = score_for_best
            best_loss = avg_train_loss
            best_ckpt = save_dir / "best_unet.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "train_loss": avg_train_loss,
                    "train_miou": train_miou,
                    "val_loss": avg_val_loss,
                    "val_miou": val_miou,
                },
                best_ckpt,
            )


if __name__ == "__main__":
    main()

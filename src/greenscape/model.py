from pathlib import Path
import segmentation_models_pytorch as smp
import torch


def build_segmentation_model(
    num_classes: int,
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
) -> torch.nn.Module:
    """Create a pretrained U-Net segmentation model and optionally load weights."""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
        state = torch.load(ckpt_file, map_location="cpu")
        if isinstance(state, dict):
            if "model_state_dict" in state:
                state = state["model_state_dict"]
            elif "state_dict" in state:
                state = state["state_dict"]
        model.load_state_dict(state)

    if device is not None:
        model = model.to(device)

    return model

from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
import torch


def predict_geotiff_to_mask(
    tif_path: str | Path,
    model: torch.nn.Module,
    num_classes: int,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 64,
    batch_size: int = 8,
) -> tuple[np.ndarray, rasterio.Affine, rasterio.crs.CRS | None]:
    """Run windowed segmentation over a georeferenced RGB GeoTIFF."""
    model.eval()
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("tile_size must be greater than overlap")

    with rasterio.open(tif_path) as src:
        if src.count < 3:
            raise ValueError(f"Expected at least 3 bands (RGB), got {src.count}")

        height, width = src.height, src.width
        transform = src.transform
        crs = src.crs
        nodata = src.nodata

        prob_sum = np.zeros((num_classes, height, width), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)

        valid_mask = np.ones((height, width), dtype=bool)
        if nodata is not None:
            raw_rgb = src.read([1, 2, 3])
            valid_mask = ~np.all(raw_rgb == nodata, axis=0)

        windows: list[Window] = []
        coords: list[tuple[int, int, int, int]] = []

        for y0 in range(0, height, step):
            for x0 in range(0, width, step):
                win_h = min(tile_size, height - y0)
                win_w = min(tile_size, width - x0)
                windows.append(Window(col_off=x0, row_off=y0, width=win_w, height=win_h))
                coords.append((y0, x0, win_h, win_w))

        with torch.no_grad():
            for i in range(0, len(windows), batch_size):
                batch_wins = windows[i : i + batch_size]
                batch_coords = coords[i : i + batch_size]
                batch_tensors = []

                for win, (_, _, win_h, win_w) in zip(batch_wins, batch_coords):
                    patch = src.read([1, 2, 3], window=win)
                    padded = np.zeros((3, tile_size, tile_size), dtype=np.float32)
                    padded[:, :win_h, :win_w] = patch.astype(np.float32) / 255.0
                    batch_tensors.append(torch.from_numpy(padded))

                x = torch.stack(batch_tensors).to(device)
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()

                for b_idx, (y0, x0, win_h, win_w) in enumerate(batch_coords):
                    p = probs[b_idx, :, :win_h, :win_w]
                    prob_sum[:, y0 : y0 + win_h, x0 : x0 + win_w] += p
                    weight_sum[y0 : y0 + win_h, x0 : x0 + win_w] += 1.0

        weight_sum = np.maximum(weight_sum, 1e-6)
        avg_probs = prob_sum / weight_sum[None, :, :]
        pred_mask = np.argmax(avg_probs, axis=0).astype(np.uint8)
        pred_mask[~valid_mask] = 0

    return pred_mask, transform, crs

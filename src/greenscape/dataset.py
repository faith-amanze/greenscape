from __future__ import annotations

from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset
import yaml

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def load_taxonomy_mapping(taxonomy_path: str | Path) -> tuple[dict[int, int], int]:
    with open(taxonomy_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ignore_index = int(cfg.get("ignore_index", 255))
    raw_map = cfg.get("source_to_target", {})
    mapping = {int(k): int(v) for k, v in raw_map.items()}
    return mapping, ignore_index


def remap_mask(raw_mask: np.ndarray, mapping: dict[int, int], ignore_index: int) -> np.ndarray:
    lut = np.full(256, ignore_index, dtype=np.int64)
    for src_id, dst_id in mapping.items():
        if 0 <= src_id < 256:
            lut[src_id] = dst_id
    clipped = np.clip(raw_mask, 0, 255).astype(np.int64)
    return lut[clipped]


class PositivePatchOrthomosaicDataset(Dataset):
    """Samples patches centered on labeled (raw_mask > 0) pixels from paired RGB + _Labelled GeoTIFFs."""

    def __init__(
        self,
        pairs: list[tuple[str | Path, str | Path]],
        taxonomy_path: str | Path = "configs/taxonomy.yaml",
        patch_size: int = 512,
        samples_per_pair: int = 64,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.pairs = [(Path(rgb), Path(lbl)) for rgb, lbl in pairs]
        self.mapping, self.ignore_index = load_taxonomy_mapping(taxonomy_path)
        self.patch_size = int(patch_size)
        self.samples_per_pair = int(samples_per_pair)
        self.augment = bool(augment)
        self.rng = np.random.default_rng(seed)

        self._centers: list[tuple[int, int, int]] = []
        for pair_idx, (_, lbl_path) in enumerate(self.pairs):
            with rasterio.open(lbl_path) as src:
                arr = src.read(1)
            ys, xs = np.where(arr > 0)
            if len(ys) == 0:
                continue
            chosen = self.rng.choice(len(ys), size=self.samples_per_pair, replace=True)
            for idx in chosen:
                self._centers.append((pair_idx, int(ys[idx]), int(xs[idx])))

        if not self._centers:
            raise ValueError("No labeled pixels (mask > 0) found across provided mask files.")

    def __len__(self) -> int:
        return len(self._centers)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair_idx, cy, cx = self._centers[index]
        rgb_path, lbl_path = self.pairs[pair_idx]
        ps = self.patch_size
        half = ps // 2

        with rasterio.open(rgb_path) as rgb_src, rasterio.open(lbl_path) as lbl_src:
            h, w = rgb_src.height, rgb_src.width
            top = max(0, min(cy - half, max(0, h - ps)))
            left = max(0, min(cx - half, max(0, w - ps)))
            win_h = min(ps, h)
            win_w = min(ps, w)
            window = Window(col_off=left, row_off=top, width=win_w, height=win_h)

            rgb = rgb_src.read([1, 2, 3], window=window).astype(np.float32) / 255.0
            lbl = lbl_src.read(1, window=window)

        if win_h < ps or win_w < ps:
            rgb_pad = np.zeros((3, ps, ps), dtype=np.float32)
            rgb_pad[:, :win_h, :win_w] = rgb
            rgb = rgb_pad

            lbl_pad = np.zeros((ps, ps), dtype=lbl.dtype)
            lbl_pad[:win_h, :win_w] = lbl
            lbl = lbl_pad

        target = remap_mask(lbl, self.mapping, self.ignore_index)

        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k:
                rgb = np.rot90(rgb, k=k, axes=(1, 2)).copy()
                target = np.rot90(target, k=k, axes=(0, 1)).copy()
            if self.rng.random() < 0.5:
                rgb = np.flip(rgb, axis=2).copy()
                target = np.flip(target, axis=1).copy()
            if self.rng.random() < 0.5:
                rgb = np.flip(rgb, axis=1).copy()
                target = np.flip(target, axis=0).copy()

        rgb_norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(rgb_norm), torch.from_numpy(target.astype(np.int64))

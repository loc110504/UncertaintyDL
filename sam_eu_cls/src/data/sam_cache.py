from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.utils.masks import pad_or_truncate_masks, resize_mask_stack


def sam_cache_file(cache_dir: str | Path, split: str, image_id: str) -> Path:
    return Path(cache_dir) / split / f"{image_id}.npz"


def empty_sam_tensors(max_masks: int, image_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    masks = torch.zeros((max_masks, image_size, image_size), dtype=torch.float32)
    valid = torch.zeros((max_masks,), dtype=torch.bool)
    return masks, valid


def load_sam_cache(
    cache_dir: str | Path,
    split: str,
    image_id: str,
    image_size: int,
    max_masks: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    cache_path = sam_cache_file(cache_dir, split, image_id)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"SAM cache missing for image_id={image_id}. "
            "Run scripts/precompute_sam_masks.py first."
        )

    with np.load(cache_path, allow_pickle=False) as data:
        masks = data["masks"] if "masks" in data else np.zeros((0,), dtype=np.uint8)
        scores = data["scores"] if "scores" in data else np.zeros((0,), dtype=np.float32)
        areas = data["areas"] if "areas" in data else np.zeros((0,), dtype=np.float32)
        boxes = data["boxes"] if "boxes" in data else np.zeros((0, 4), dtype=np.float32)
        stability = data["stability"] if "stability" in data else np.zeros((0,), dtype=np.float32)
        orig_size = data["orig_size"] if "orig_size" in data else np.array([0, 0], dtype=np.int64)

    if masks.ndim == 1 or masks.size == 0:
        masks = np.zeros((0, image_size, image_size), dtype=np.uint8)
    resized_masks = resize_mask_stack(masks, (image_size, image_size))
    mask_tensor, valid_tensor = pad_or_truncate_masks(
        resized_masks,
        max_masks=max_masks,
        height=image_size,
        width=image_size,
    )
    extras = {
        "scores": scores,
        "areas": areas,
        "boxes": boxes,
        "stability": stability,
        "orig_size": orig_size,
        "cache_path": str(cache_path),
    }
    return mask_tensor, valid_tensor, extras

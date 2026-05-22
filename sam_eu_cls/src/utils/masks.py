from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image


def trimap_to_binary_mask(trimap: Image.Image, foreground_mode: str) -> np.ndarray:
    arr = np.array(trimap)
    if foreground_mode == "fg_only":
        mask = arr == 1
    elif foreground_mode == "fg_plus_border":
        mask = arr != 2
    else:
        raise ValueError(f"Unsupported foreground_mode={foreground_mode}")
    return mask.astype(np.uint8)


def resize_binary_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    pil_mask = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    resized = pil_mask.resize((size[1], size[0]), resample=Image.NEAREST)
    return (np.array(resized) > 127).astype(np.uint8)


def resize_mask_stack(masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if masks.size == 0:
        return np.zeros((0, size[0], size[1]), dtype=np.uint8)
    return np.stack([resize_binary_mask(mask, size) for mask in masks], axis=0)


def pad_or_truncate_masks(
    masks: np.ndarray,
    max_masks: int,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    padded = torch.zeros((max_masks, height, width), dtype=torch.float32)
    valid = torch.zeros((max_masks,), dtype=torch.bool)

    if masks.size == 0:
        return padded, valid

    count = min(max_masks, masks.shape[0])
    padded[:count] = torch.from_numpy(masks[:count].astype(np.float32))
    valid[:count] = True
    return padded, valid


def denormalize_image(
    image: torch.Tensor,
    mean: Iterable[float],
    std: Iterable[float],
) -> torch.Tensor:
    mean_tensor = torch.tensor(list(mean), dtype=image.dtype, device=image.device).view(-1, 1, 1)
    std_tensor = torch.tensor(list(std), dtype=image.dtype, device=image.device).view(-1, 1, 1)
    return image * std_tensor + mean_tensor


def overlay_mask_on_image(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[float, float, float],
    alpha: float = 0.45,
) -> np.ndarray:
    output = image.copy()
    mask_bool = mask.astype(bool)
    color_arr = np.array(color, dtype=np.float32)
    output[mask_bool] = (1.0 - alpha) * output[mask_bool] + alpha * color_arr
    return output


def image_id_from_path(path: str | Path) -> str:
    return Path(path).stem

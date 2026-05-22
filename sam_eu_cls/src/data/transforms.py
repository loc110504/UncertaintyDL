from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.utils.masks import resize_mask_stack

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DeterministicPetTransform:
    def __init__(self, image_size: int):
        self.output_size = (image_size, image_size)

    def __call__(
        self,
        image: Image.Image,
        gt_mask: np.ndarray,
        sam_masks: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = TF.resize(image, self.output_size, interpolation=InterpolationMode.BILINEAR)
        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)

        gt_mask_resized = resize_mask_stack(gt_mask[None], self.output_size)[0]
        gt_mask_tensor = torch.from_numpy(gt_mask_resized.astype(np.float32)).unsqueeze(0)

        sam_masks_resized = resize_mask_stack(sam_masks, self.output_size)
        sam_masks_tensor = torch.from_numpy(sam_masks_resized.astype(np.float32))
        return image_tensor, gt_mask_tensor, sam_masks_tensor


def build_transform(transform_mode: str, image_size: int) -> DeterministicPetTransform:
    if transform_mode not in {"deterministic", "default"}:
        raise ValueError(f"Unsupported transform_mode={transform_mode}")
    return DeterministicPetTransform(image_size=image_size)

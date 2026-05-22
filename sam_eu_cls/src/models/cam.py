from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def class_activation_map(
    features: torch.Tensor,
    classifier_weight: torch.Tensor,
    labels: torch.Tensor,
    out_size: Tuple[int, int],
    normalize: bool = True,
    relu: bool = True,
) -> torch.Tensor:
    weights = classifier_weight[labels]
    cam = (features * weights[:, :, None, None]).sum(dim=1, keepdim=True)
    if relu:
        cam = F.relu(cam)
    cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)

    if normalize:
        batch_size = cam.shape[0]
        cam_flat = cam.view(batch_size, -1)
        cam_min = cam_flat.min(dim=1)[0].view(batch_size, 1, 1, 1)
        cam_max = cam_flat.max(dim=1)[0].view(batch_size, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-6)
    return cam

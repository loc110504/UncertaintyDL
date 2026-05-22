from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import OxfordIIITPet

from src.data.sam_cache import empty_sam_tensors, load_sam_cache
from src.data.transforms import build_transform
from src.utils.masks import image_id_from_path, trimap_to_binary_mask

LOGGER = logging.getLogger(__name__)


class OxfordPetBinarySAMDataset(Dataset):
    class_names = ["cat", "dog"]

    def __init__(
        self,
        root: str,
        split: str,
        image_size: int,
        sam_cache_dir: Optional[str],
        use_sam_cache: bool,
        use_segmentation: bool,
        foreground_mode: str,
        transform_mode: str,
        download: bool = True,
        max_masks: int = 32,
        val_ratio: float = 0.2,
        seed: int = 42,
    ):
        self.root = root
        self.split = split
        self.image_size = image_size
        self.sam_cache_dir = sam_cache_dir
        self.use_sam_cache = use_sam_cache
        self.use_segmentation = use_segmentation
        self.foreground_mode = foreground_mode
        self.max_masks = max_masks
        self.val_ratio = val_ratio
        self.seed = seed
        self.transform = build_transform(transform_mode=transform_mode, image_size=image_size)

        base_split = "trainval" if split in {"train", "val"} else split
        self.cache_split = "trainval" if split in {"train", "val", "trainval"} else split
        self.base_dataset = OxfordIIITPet(
            root=root,
            split=base_split,
            target_types=["binary-category", "segmentation"],
            download=download,
        )
        self.indices = self._build_indices(split=split, base_len=len(self.base_dataset))
        self._log_label_examples()
        self._log_trimap_examples()

    def _build_indices(self, split: str, base_len: int) -> list[int]:
        indices = list(range(base_len))
        if split not in {"train", "val"}:
            return indices

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(base_len).tolist()
        val_size = max(1, int(round(base_len * self.val_ratio)))
        val_indices = sorted(perm[:val_size])
        train_indices = sorted(perm[val_size:])
        return train_indices if split == "train" else val_indices

    def _log_label_examples(self) -> None:
        example_lines = []
        for local_idx in self.indices[:5]:
            image_path = self.base_dataset._images[local_idx]
            _, targets = self.base_dataset[local_idx]
            label = targets[0]
            example_lines.append(f"{Path(image_path).name}:{label}")
        if example_lines:
            LOGGER.info("OxfordIIITPet label examples: %s", ", ".join(example_lines))

    def _log_trimap_examples(self) -> None:
        if not self.use_segmentation:
            return
        unique_lines = []
        for local_idx in self.indices[:3]:
            _, targets = self.base_dataset[local_idx]
            trimap = targets[1]
            unique_vals = np.unique(np.array(trimap)).tolist()
            unique_lines.append(str(unique_vals))
        if unique_lines:
            LOGGER.info("OxfordIIITPet trimap unique values: %s", ", ".join(unique_lines))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        base_index = self.indices[index]
        image, targets = self.base_dataset[base_index]
        label, trimap = targets
        image_path = self.base_dataset._images[base_index]
        image_id = image_id_from_path(image_path)

        if self.use_segmentation:
            gt_mask = trimap_to_binary_mask(trimap, foreground_mode=self.foreground_mode)
        else:
            gt_mask = np.zeros((image.height, image.width), dtype=np.uint8)

        if self.use_sam_cache:
            if not self.sam_cache_dir:
                raise ValueError("sam_cache_dir must be provided when use_sam_cache=True")
            sam_masks_tensor, sam_valid, _ = load_sam_cache(
                cache_dir=self.sam_cache_dir,
                split=self.cache_split,
                image_id=image_id,
                image_size=self.image_size,
                max_masks=self.max_masks,
            )
            sam_masks = sam_masks_tensor.numpy().astype(np.uint8)
        else:
            sam_masks_tensor, sam_valid = empty_sam_tensors(self.max_masks, self.image_size)
            sam_masks = sam_masks_tensor.numpy().astype(np.uint8)

        image_tensor, gt_mask_tensor, sam_masks_tensor = self.transform(image, gt_mask, sam_masks)
        return {
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "gt_mask": gt_mask_tensor,
            "sam_masks": sam_masks_tensor,
            "sam_valid": sam_valid,
            "image_id": image_id,
            "path": str(image_path),
        }


def build_dataset_from_config(
    cfg,
    split: str,
    project_root: str | Path,
    use_sam_cache: Optional[bool] = None,
    use_segmentation: Optional[bool] = None,
) -> OxfordPetBinarySAMDataset:
    use_sam_cache = cfg.sam.enabled if use_sam_cache is None else use_sam_cache
    use_segmentation = cfg.sam.enabled if use_segmentation is None else use_segmentation

    project_root = Path(project_root)
    data_root = project_root / cfg.dataset.root
    sam_cache_dir = project_root / cfg.sam.cache_dir if use_sam_cache else None

    return OxfordPetBinarySAMDataset(
        root=str(data_root),
        split=split,
        image_size=cfg.dataset.image_size,
        sam_cache_dir=str(sam_cache_dir) if sam_cache_dir else None,
        use_sam_cache=use_sam_cache,
        use_segmentation=use_segmentation,
        foreground_mode=cfg.dataset.foreground_mode,
        transform_mode="deterministic",
        download=cfg.dataset.download,
        max_masks=cfg.sam.max_masks_per_image,
        val_ratio=cfg.dataset.val_ratio,
        seed=cfg.seed,
    )

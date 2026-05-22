from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.masks import image_id_from_path
from src.utils.sam import build_sam_mask_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True, choices=["trainval", "test"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def sort_annotations(annotations, sort_by: str):
    if sort_by == "predicted_iou":
        return sorted(annotations, key=lambda ann: ann.get("predicted_iou", 0.0), reverse=True)
    if sort_by == "area":
        return sorted(annotations, key=lambda ann: ann.get("area", 0.0), reverse=True)
    raise ValueError(f"Unsupported sam.sort_by={sort_by}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    cfg = load_config(config_path)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _, mask_generator = build_sam_mask_generator(cfg=cfg, project_root=PROJECT_ROOT, device=device)

    dataset = OxfordIIITPet(
        root=str(PROJECT_ROOT / cfg.dataset.root),
        split=args.split,
        target_types="binary-category",
        download=cfg.dataset.download,
    )
    output_dir = PROJECT_ROOT / cfg.sam.cache_dir / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = dataset._images
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]

    for image_path in tqdm(image_paths, desc=f"SAM cache {args.split}"):
        image_id = image_id_from_path(image_path)
        out_path = output_dir / f"{image_id}.npz"
        if out_path.exists() and not args.overwrite:
            continue

        image_np = np.array(Image.open(image_path).convert("RGB"))
        annotations = sort_annotations(
            mask_generator.generate(image_np),
            sort_by=cfg.sam.sort_by,
        )
        annotations = annotations[: cfg.sam.max_masks_per_image]

        if annotations:
            masks = np.stack(
                [ann["segmentation"].astype(np.uint8) for ann in annotations],
                axis=0,
            )
            scores = np.array(
                [ann.get("predicted_iou", 0.0) for ann in annotations],
                dtype=np.float32,
            )
            stability = np.array(
                [ann.get("stability_score", 0.0) for ann in annotations],
                dtype=np.float32,
            )
            areas = np.array([ann.get("area", 0.0) for ann in annotations], dtype=np.float32)
            boxes = np.array([ann.get("bbox", [0, 0, 0, 0]) for ann in annotations], dtype=np.float32)
        else:
            masks = np.zeros((0, image_np.shape[0], image_np.shape[1]), dtype=np.uint8)
            scores = np.zeros((0,), dtype=np.float32)
            stability = np.zeros((0,), dtype=np.float32)
            areas = np.zeros((0,), dtype=np.float32)
            boxes = np.zeros((0, 4), dtype=np.float32)

        np.savez_compressed(
            out_path,
            masks=masks,
            scores=scores,
            stability=stability,
            areas=areas,
            boxes=boxes,
            orig_size=np.array(image_np.shape[:2], dtype=np.int64),
        )


if __name__ == "__main__":
    main()

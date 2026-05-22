from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.oxford_pet_binary import build_dataset_from_config
from src.losses.sam_uncertainty import sam_guided_uncertainty_loss
from src.models.classifier import build_classifier
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config, resolve_path
from src.utils.masks import overlay_mask_on_image
from src.utils.runner import build_dataloader, move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def tensor_mask_to_numpy(mask: torch.Tensor) -> np.ndarray:
    return (mask.detach().cpu().numpy() > 0.5).astype(np.uint8)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (PROJECT_ROOT / checkpoint_path).resolve()

    cfg = load_config(config_path)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_root = resolve_path(cfg.output_dir, PROJECT_ROOT)
    vis_dir = output_root / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    use_sam = cfg.loss.name == "sam_edl"
    dataset = build_dataset_from_config(
        cfg=cfg,
        split=args.split,
        project_root=PROJECT_ROOT,
        use_sam_cache=use_sam,
        use_segmentation=True,
    )
    loader = build_dataloader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.dataset.num_workers,
        pin_memory=cfg.dataset.pin_memory,
    )

    model = build_classifier(
        backbone_name=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        pretrained=False,
        output_type=cfg.model.output_type,
    ).to(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    with torch.no_grad():
        for sample_idx, batch in enumerate(loader):
            if sample_idx >= args.num_samples:
                break

            image_id = batch["image_id"][0]
            image_path = Path(batch["path"][0])
            batch = move_batch_to_device(batch, device=device)
            out = model(batch["image"])

            gt_mask = tensor_mask_to_numpy(batch["gt_mask"][0, 0])
            sam_masks = batch["sam_masks"][0]
            sam_valid = batch["sam_valid"][0]

            if use_sam:
                _, aux = sam_guided_uncertainty_loss(
                    alpha=out["alpha"],
                    features=out["features"],
                    classifier_weight=model.classifier.weight,
                    labels=batch["label"],
                    gt_mask=batch["gt_mask"],
                    sam_masks=batch["sam_masks"],
                    sam_valid=batch["sam_valid"],
                    selection=cfg.loss.sam_selection,
                    detach_cam_target=cfg.loss.detach_cam_target,
                    reduction="none",
                )
                selected_mask = tensor_mask_to_numpy(aux["selected_mask"][0, 0])
                cam = aux["cam"][0, 0].cpu().numpy()
            else:
                selected_mask = np.zeros_like(gt_mask)
                cam = np.zeros_like(gt_mask, dtype=np.float32)

            original = np.array(Image.open(image_path).convert("RGB").resize((cfg.dataset.image_size, cfg.dataset.image_size)))
            original = original.astype(np.float32) / 255.0

            top_masks = []
            valid_masks = sam_masks[sam_valid]
            for top_idx in range(3):
                if top_idx < valid_masks.shape[0]:
                    top_masks.append(tensor_mask_to_numpy(valid_masks[top_idx]))
                else:
                    top_masks.append(np.zeros_like(gt_mask))

            overlay = overlay_mask_on_image(original, selected_mask, color=(1.0, 0.2, 0.2))

            fig, axes = plt.subplots(2, 3, figsize=(12, 8))
            axes = axes.flatten()
            axes[0].imshow(original)
            axes[0].set_title("Image")
            axes[1].imshow(gt_mask, cmap="gray")
            axes[1].set_title("GT mask")
            axes[2].imshow(top_masks[0], cmap="gray")
            axes[2].set_title("SAM top-1")
            axes[3].imshow(top_masks[1], cmap="gray")
            axes[3].set_title("SAM top-2")
            axes[4].imshow(top_masks[2], cmap="gray")
            axes[4].set_title("SAM top-3")
            axes[5].imshow(overlay)
            axes[5].imshow(cam, cmap="jet", alpha=0.45)
            axes[5].set_title("Selected SAM + CAM")
            for axis in axes:
                axis.axis("off")

            fig.tight_layout()
            fig.savefig(vis_dir / f"{image_id}_sam_overlay.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()

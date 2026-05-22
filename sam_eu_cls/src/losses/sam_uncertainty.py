from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.cam import class_activation_map


def _compute_iou_scores(
    sam_masks: torch.Tensor,
    sam_valid: torch.Tensor,
    gt_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    gt = gt_mask[:, 0] > 0.5
    pred = sam_masks > 0.5
    inter = (pred & gt[:, None]).float().sum(dim=(2, 3))
    union = (pred | gt[:, None]).float().sum(dim=(2, 3))
    iou = inter / (union + eps)
    return iou.masked_fill(~sam_valid, -1.0)


def select_sam_mask_by_gt_iou(
    sam_masks: torch.Tensor,
    sam_valid: torch.Tensor,
    gt_mask: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    iou = _compute_iou_scores(sam_masks=sam_masks, sam_valid=sam_valid, gt_mask=gt_mask, eps=eps)
    best_idx = iou.argmax(dim=1)
    best_iou = iou.gather(1, best_idx[:, None]).squeeze(1).clamp(min=0.0)
    batch_indices = torch.arange(sam_masks.size(0), device=sam_masks.device)
    selected = sam_masks[batch_indices, best_idx][:, None].float()
    return selected, best_iou


def _select_indices(
    sam_masks: torch.Tensor,
    sam_valid: torch.Tensor,
    iou_scores: torch.Tensor,
    selection: str,
) -> torch.Tensor:
    if selection == "oracle_gt_iou":
        return iou_scores.argmax(dim=1)

    if selection == "largest":
        areas = sam_masks.float().sum(dim=(2, 3)).masked_fill(~sam_valid, -1.0)
        return areas.argmax(dim=1)

    if selection == "random":
        selected = []
        for valid_mask in sam_valid:
            valid_idx = torch.nonzero(valid_mask, as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                selected.append(torch.zeros((), device=sam_masks.device, dtype=torch.long))
            else:
                choice = torch.randint(valid_idx.numel(), (1,), device=sam_masks.device)
                selected.append(valid_idx[choice].squeeze(0))
        return torch.stack(selected, dim=0)

    raise ValueError(f"Unsupported sam selection mode={selection}")


def sam_guided_uncertainty_loss(
    alpha: torch.Tensor,
    features: torch.Tensor,
    classifier_weight: torch.Tensor,
    labels: torch.Tensor,
    gt_mask: torch.Tensor,
    sam_masks: torch.Tensor,
    sam_valid: torch.Tensor,
    selection: str = "oracle_gt_iou",
    detach_cam_target: bool = True,
    eps: float = 1e-6,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    num_classes = alpha.shape[1]
    strength = alpha.sum(dim=1)
    u_pred = num_classes / strength

    iou_scores = _compute_iou_scores(
        sam_masks=sam_masks,
        sam_valid=sam_valid,
        gt_mask=gt_mask,
        eps=eps,
    )
    oracle_idx = iou_scores.argmax(dim=1)
    oracle_iou = iou_scores.gather(1, oracle_idx[:, None]).squeeze(1).clamp(min=0.0)

    selected_idx = _select_indices(
        sam_masks=sam_masks,
        sam_valid=sam_valid,
        iou_scores=iou_scores,
        selection=selection,
    )
    batch_indices = torch.arange(sam_masks.size(0), device=sam_masks.device)
    selected_mask = sam_masks[batch_indices, selected_idx][:, None].float()
    selected_iou = iou_scores.gather(1, selected_idx[:, None]).squeeze(1).clamp(min=0.0)

    cam = class_activation_map(
        features=features,
        classifier_weight=classifier_weight,
        labels=labels,
        out_size=gt_mask.shape[-2:],
    )
    cam_target = cam.detach() if detach_cam_target else cam
    cam_support = (cam_target * selected_mask).sum(dim=(1, 2, 3)) / (
        cam_target.sum(dim=(1, 2, 3)) + eps
    )

    reliability = (selected_iou * cam_support).clamp(0.0, 1.0)
    u_target = (1.0 - reliability).clamp(0.0, 1.0).detach()

    per_sample_loss = (u_pred - u_target) ** 2
    if reduction == "mean":
        loss = per_sample_loss.mean()
    elif reduction == "none":
        loss = per_sample_loss
    else:
        raise ValueError(f"Unsupported reduction={reduction}")

    aux = {
        "u_pred": u_pred.detach(),
        "u_target": u_target.detach(),
        "cam_support": cam_support.detach(),
        "sam_selected_iou": selected_iou.detach(),
        "sam_best_iou": oracle_iou.detach(),
        "selected_mask": selected_mask.detach(),
        "cam": cam.detach(),
    }
    return loss, aux

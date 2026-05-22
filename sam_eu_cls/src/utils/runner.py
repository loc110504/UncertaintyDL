from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.losses.evidential import dirichlet_kl_to_uniform, edl_nll_loss, kl_weight
from src.losses.sam_uncertainty import sam_guided_uncertainty_loss
from src.metrics.calibration import (
    expected_calibration_error,
    mean_brier,
    mean_nll,
    per_sample_brier,
    per_sample_nll,
)
from src.metrics.classification import compute_classification_metrics
from src.metrics.uncertainty import error_detection_metrics, risk_coverage_curve, safe_pearsonr


def build_dataloader(dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def build_optimizer(cfg, model: torch.nn.Module):
    if cfg.optimizer.name != "adamw":
        raise ValueError(f"Unsupported optimizer={cfg.optimizer.name}")
    return AdamW(
        model.parameters(),
        lr=cfg.optimizer.lr,
        weight_decay=cfg.optimizer.weight_decay,
    )


def build_scheduler(cfg, optimizer, epochs: int):
    if cfg.scheduler.name != "cosine":
        raise ValueError(f"Unsupported scheduler={cfg.scheduler.name}")

    warmup_epochs = int(cfg.scheduler.warmup_epochs)
    min_lr = float(cfg.scheduler.min_lr)
    base_lr = float(cfg.optimizer.lr)
    min_ratio = min_lr / base_lr if base_lr > 0 else 0.0

    def lr_lambda(epoch_index: int) -> float:
        epoch = epoch_index + 1
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            return max(epoch / float(warmup_epochs), min_ratio)

        if epochs <= warmup_epochs:
            return min_ratio

        progress = (epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def sam_lambda_for_epoch(cfg, epoch: int) -> float:
    warmup_epochs = int(cfg.loss.sam_warmup_epochs)
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return 0.0
    return float(cfg.loss.lambda_sam)


def compute_training_loss(
    cfg,
    model: torch.nn.Module,
    batch: dict[str, Any],
    out: dict[str, torch.Tensor],
    epoch: int,
) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
    labels = batch["label"]
    zero = out["logits"].new_tensor(0.0)
    aux: dict[str, torch.Tensor] = {}

    if cfg.loss.name == "ce":
        total_loss = F.cross_entropy(out["logits"], labels)
        confidence = out["prob"].max(dim=1).values
        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_cls": float(total_loss.detach().item()),
            "loss_kl": 0.0,
            "loss_sam_unc": 0.0,
            "u_pred_mean": float((1.0 - confidence).mean().detach().item()),
            "u_target_mean": 0.0,
            "sam_best_iou_mean": 0.0,
            "cam_support_mean": 0.0,
        }
        return total_loss, metrics, aux

    loss_cls = edl_nll_loss(out["alpha"], labels)
    loss_kl = dirichlet_kl_to_uniform(out["alpha"], labels, cfg.model.num_classes)
    current_kl_weight = kl_weight(
        epoch=epoch,
        max_weight=cfg.loss.lambda_kl_max,
        anneal_epochs=cfg.loss.kl_anneal_epochs,
    )
    total_loss = loss_cls + current_kl_weight * loss_kl
    metrics = {
        "loss_total": float(total_loss.detach().item()),
        "loss_cls": float(loss_cls.detach().item()),
        "loss_kl": float(loss_kl.detach().item()),
        "loss_sam_unc": 0.0,
        "u_pred_mean": float(out["uncertainty"].mean().detach().item()),
        "u_target_mean": 0.0,
        "sam_best_iou_mean": 0.0,
        "cam_support_mean": 0.0,
    }

    if cfg.loss.name == "edl":
        return total_loss, metrics, aux

    loss_sam, aux = sam_guided_uncertainty_loss(
        alpha=out["alpha"],
        features=out["features"],
        classifier_weight=model.classifier.weight,
        labels=labels,
        gt_mask=batch["gt_mask"],
        sam_masks=batch["sam_masks"],
        sam_valid=batch["sam_valid"],
        selection=cfg.loss.sam_selection,
        detach_cam_target=cfg.loss.detach_cam_target,
    )
    lambda_sam_epoch = sam_lambda_for_epoch(cfg, epoch=epoch)
    total_loss = total_loss + lambda_sam_epoch * loss_sam
    metrics.update(
        {
            "loss_total": float(total_loss.detach().item()),
            "loss_sam_unc": float(loss_sam.detach().item()),
            "u_target_mean": float(aux["u_target"].mean().item()),
            "sam_best_iou_mean": float(aux["sam_best_iou"].mean().item()),
            "cam_support_mean": float(aux["cam_support"].mean().item()),
        }
    )
    return total_loss, metrics, aux


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def evaluate_model(
    cfg,
    model: torch.nn.Module,
    loader,
    device: torch.device,
    max_batches: int | None = None,
    store_predictions: bool = False,
) -> dict[str, Any]:
    model.eval()

    labels_all = []
    preds_all = []
    probs_all = []
    confidence_all = []
    uncertainty_all = []
    correct_all = []
    nll_all = []
    brier_all = []
    prediction_rows = []

    sam_best_iou_all = []
    cam_support_all = []
    u_target_all = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            batch = move_batch_to_device(batch, device=device)
            out = model(batch["image"])

            prob = out["prob"].detach().cpu().numpy()
            labels = batch["label"].detach().cpu().numpy()
            preds = prob.argmax(axis=1)
            confidence = prob.max(axis=1)
            if "uncertainty" in out:
                uncertainty = out["uncertainty"].detach().cpu().numpy()
            else:
                uncertainty = 1.0 - confidence

            correct = (preds == labels).astype(np.int64)
            per_nll = per_sample_nll(prob=prob, labels=labels)
            per_brier = per_sample_brier(prob=prob, labels=labels, num_classes=cfg.model.num_classes)

            labels_all.append(labels)
            preds_all.append(preds)
            probs_all.append(prob)
            confidence_all.append(confidence)
            uncertainty_all.append(uncertainty)
            correct_all.append(correct)
            nll_all.append(per_nll)
            brier_all.append(per_brier)

            if cfg.loss.name == "sam_edl":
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
                sam_best_iou_all.append(aux["sam_best_iou"].cpu().numpy())
                cam_support_all.append(aux["cam_support"].cpu().numpy())
                u_target_all.append(aux["u_target"].cpu().numpy())
            else:
                aux = {}

            if store_predictions:
                for sample_idx in range(labels.shape[0]):
                    row = {
                        "image_id": batch["image_id"][sample_idx],
                        "path": batch["path"][sample_idx],
                        "label": int(labels[sample_idx]),
                        "pred": int(preds[sample_idx]),
                        "correct": int(correct[sample_idx]),
                        "prob_cat": float(prob[sample_idx, 0]),
                        "prob_dog": float(prob[sample_idx, 1]),
                        "confidence": float(confidence[sample_idx]),
                        "uncertainty": float(uncertainty[sample_idx]),
                        "nll": float(per_nll[sample_idx]),
                        "brier": float(per_brier[sample_idx]),
                    }
                    if cfg.loss.name == "sam_edl":
                        row["sam_best_iou"] = float(aux["sam_best_iou"][sample_idx].item())
                        row["cam_support"] = float(aux["cam_support"][sample_idx].item())
                        row["u_target"] = float(aux["u_target"][sample_idx].item())
                    prediction_rows.append(row)

    labels_np = np.concatenate(labels_all) if labels_all else np.array([], dtype=np.int64)
    preds_np = np.concatenate(preds_all) if preds_all else np.array([], dtype=np.int64)
    probs_np = np.concatenate(probs_all) if probs_all else np.zeros((0, cfg.model.num_classes), dtype=np.float32)
    confidence_np = np.concatenate(confidence_all) if confidence_all else np.array([], dtype=np.float32)
    uncertainty_np = np.concatenate(uncertainty_all) if uncertainty_all else np.array([], dtype=np.float32)
    correct_np = np.concatenate(correct_all) if correct_all else np.array([], dtype=np.int64)

    metrics = compute_classification_metrics(
        labels=labels_np,
        preds=preds_np,
        num_classes=cfg.model.num_classes,
    )
    metrics.update(
        {
            "nll": mean_nll(prob=probs_np, labels=labels_np) if labels_np.size else 0.0,
            "brier": mean_brier(prob=probs_np, labels=labels_np, num_classes=cfg.model.num_classes)
            if labels_np.size
            else 0.0,
            "ece": expected_calibration_error(
                confidence=confidence_np,
                correct=correct_np,
                n_bins=cfg.metrics.ece_bins,
            )
            if confidence_np.size
            else 0.0,
        }
    )
    metrics.update(error_detection_metrics(correct=correct_np, uncertainty=uncertainty_np))

    risk_curve = risk_coverage_curve(correct=correct_np, uncertainty=uncertainty_np)
    metrics["aurc"] = risk_curve["aurc"]

    if cfg.loss.name == "sam_edl" and sam_best_iou_all:
        sam_best_iou_np = np.concatenate(sam_best_iou_all)
        cam_support_np = np.concatenate(cam_support_all)
        u_target_np = np.concatenate(u_target_all)
        metrics.update(
            {
                "sam_best_iou_mean": float(sam_best_iou_np.mean()),
                "sam_best_iou_median": float(np.median(sam_best_iou_np)),
                "cam_support_mean": float(cam_support_np.mean()),
                "u_target_mean": float(u_target_np.mean()),
                "corr_uncertainty_with_error": safe_pearsonr(uncertainty_np, 1.0 - correct_np),
                "corr_uncertainty_with_1_minus_sam_iou": safe_pearsonr(
                    uncertainty_np,
                    1.0 - sam_best_iou_np,
                ),
            }
        )

    return {
        "metrics": metrics,
        "predictions": prediction_rows,
        "risk_coverage": risk_curve,
    }

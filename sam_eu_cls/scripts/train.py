from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.oxford_pet_binary import build_dataset_from_config
from src.models.classifier import build_classifier
from src.utils.checkpoint import checkpoint_dir, load_checkpoint, save_checkpoint, update_best_checkpoints
from src.utils.config import dump_config, load_config, resolve_path
from src.utils.logging import log_metrics, setup_logger
from src.utils.runner import (
    build_dataloader,
    build_optimizer,
    build_scheduler,
    compute_training_loss,
    evaluate_model,
    move_batch_to_device,
)
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    cfg = load_config(config_path)

    if args.debug:
        cfg.train.epochs = min(int(cfg.train.epochs), 1)
        cfg.train.debug_max_batches = 2

    output_root = resolve_path(cfg.output_dir, PROJECT_ROOT)
    run_dir = output_root / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger, writer = setup_logger(cfg.run_name, run_dir)
    dump_config(cfg, run_dir / "config_resolved.yaml")

    set_seed(cfg.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    use_sam = cfg.loss.name == "sam_edl"
    train_dataset = build_dataset_from_config(
        cfg=cfg,
        split="train",
        project_root=PROJECT_ROOT,
        use_sam_cache=use_sam,
        use_segmentation=use_sam,
    )
    val_dataset = build_dataset_from_config(
        cfg=cfg,
        split="val",
        project_root=PROJECT_ROOT,
        use_sam_cache=use_sam,
        use_segmentation=use_sam,
    )
    train_loader = build_dataloader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.dataset.num_workers,
        pin_memory=cfg.dataset.pin_memory,
    )
    val_loader = build_dataloader(
        val_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.dataset.num_workers,
        pin_memory=cfg.dataset.pin_memory,
    )

    model = build_classifier(
        backbone_name=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        output_type=cfg.model.output_type,
    ).to(device)
    optimizer = build_optimizer(cfg=cfg, model=model)
    scheduler = build_scheduler(cfg=cfg, optimizer=optimizer, epochs=cfg.train.epochs)
    scaler = GradScaler(enabled=bool(cfg.train.amp) and device.type == "cuda")

    start_epoch = 0
    best_metrics = {
        "accuracy": float("-inf"),
        "ece": float("inf"),
        "error_auroc": float("-inf"),
    }
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = (PROJECT_ROOT / resume_path).resolve()
        checkpoint = load_checkpoint(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best_metrics.update(checkpoint.get("best_metrics", {}))
        start_epoch = int(checkpoint["epoch"]) + 1
        logger.info("Resumed from %s at epoch %d", resume_path, start_epoch)

    ckpt_dir = checkpoint_dir(output_root, cfg.run_name)
    amp_enabled = bool(cfg.train.amp) and device.type == "cuda"

    for epoch_idx in range(start_epoch, int(cfg.train.epochs)):
        epoch = epoch_idx + 1
        model.train()
        running = {
            "loss_total": 0.0,
            "loss_cls": 0.0,
            "loss_kl": 0.0,
            "loss_sam_unc": 0.0,
            "u_pred_mean": 0.0,
            "u_target_mean": 0.0,
            "sam_best_iou_mean": 0.0,
            "cam_support_mean": 0.0,
        }
        seen_samples = 0

        for batch_idx, batch in enumerate(train_loader):
            if cfg.train.debug_max_batches is not None and batch_idx >= cfg.train.debug_max_batches:
                break

            batch = move_batch_to_device(batch, device=device)
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=amp_enabled):
                out = model(batch["image"])
                loss, batch_metrics, _ = compute_training_loss(
                    cfg=cfg,
                    model=model,
                    batch=batch,
                    out=out,
                    epoch=epoch,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            batch_size = batch["label"].shape[0]
            seen_samples += batch_size
            for key in running:
                running[key] += batch_metrics[key] * batch_size

        scheduler.step()
        train_metrics = {f"train/{key}": value / max(seen_samples, 1) for key, value in running.items()}

        val_result = evaluate_model(
            cfg=cfg,
            model=model,
            loader=val_loader,
            device=device,
            max_batches=cfg.train.debug_max_batches,
            store_predictions=False,
        )
        val_metrics = {f"val/{key}": value for key, value in val_result["metrics"].items() if isinstance(value, (int, float))}

        logger.info("Epoch %d/%d", epoch, cfg.train.epochs)
        log_metrics(logger, writer, train_metrics, epoch)
        log_metrics(logger, writer, val_metrics, epoch)

        state = {
            "epoch": epoch_idx,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_metrics": best_metrics,
            "config": cfg.to_dict(),
        }
        best_metrics = update_best_checkpoints(
            state=state,
            ckpt_dir=ckpt_dir,
            metrics=val_result["metrics"],
            best_metrics=best_metrics,
        )
        state["best_metrics"] = best_metrics
        save_checkpoint(state, ckpt_dir / "last.pt")

    writer.close()


if __name__ == "__main__":
    main()

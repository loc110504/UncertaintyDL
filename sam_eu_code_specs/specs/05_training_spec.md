# 05 — Training and Experiment Specification

## 1. Training modes

Required configs:

```text
configs/resnet50_ce.yaml
configs/mobilenetv3_ce.yaml
configs/resnet50_edl.yaml
configs/mobilenetv3_edl.yaml
configs/resnet50_sam_edl.yaml
configs/mobilenetv3_sam_edl.yaml
```

## 2. Training script

Create:

```text
scripts/train.py
```

CLI:

```bash
python scripts/train.py --config configs/resnet50_ce.yaml
python scripts/train.py --config configs/resnet50_edl.yaml
python scripts/train.py --config configs/resnet50_sam_edl.yaml

python scripts/train.py --config configs/mobilenetv3_ce.yaml
python scripts/train.py --config configs/mobilenetv3_edl.yaml
python scripts/train.py --config configs/mobilenetv3_sam_edl.yaml
```

## 3. Training loop

Pseudo-code:

```python
for epoch in range(start_epoch, epochs):
    model.train()
    for batch in train_loader:
        image = batch["image"].to(device)
        label = batch["label"].to(device)

        out = model(image)

        if cfg.loss.name == "ce":
            loss = F.cross_entropy(out["logits"], label)

        elif cfg.loss.name == "edl":
            loss_cls = edl_nll_loss(out["alpha"], label)
            loss_kl = dirichlet_kl_to_uniform(out["alpha"], label, C)
            loss = loss_cls + kl_w(epoch) * loss_kl

        elif cfg.loss.name == "sam_edl":
            gt_mask = batch["gt_mask"].to(device)
            sam_masks = batch["sam_masks"].to(device)
            sam_valid = batch["sam_valid"].to(device)

            loss_cls = edl_nll_loss(out["alpha"], label)
            loss_kl = dirichlet_kl_to_uniform(out["alpha"], label, C)
            loss_sam, aux = sam_guided_uncertainty_loss(
                alpha=out["alpha"],
                features=out["features"],
                classifier_weight=model.classifier.weight,
                labels=label,
                gt_mask=gt_mask,
                sam_masks=sam_masks,
                sam_valid=sam_valid,
            )
            loss = loss_cls + kl_w(epoch) * loss_kl + cfg.loss.lambda_sam * loss_sam

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
        optimizer.step()
```

## 4. Optimizer

Recommended:

```yaml
optimizer:
  name: "adamw"
  lr: 3.0e-4
  weight_decay: 1.0e-4
```

For ResNet50, optionally use lower LR:

```yaml
lr: 1.0e-4
```

## 5. Scheduler

Recommended:

```yaml
scheduler:
  name: "cosine"
  warmup_epochs: 2
  min_lr: 1.0e-6
```

## 6. Epochs and batch size

First debug run:

```yaml
epochs: 3
batch_size: 8
```

Full run:

```yaml
epochs: 30
batch_size: 32
```

If GPU memory is small, use:

```yaml
batch_size: 16
amp: true
```

## 7. Mixed precision

Use AMP:

```python
with torch.cuda.amp.autocast(enabled=cfg.train.amp):
    out = model(image)
    loss = ...
```

Then:

```python
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## 8. Checkpoints

Save:

```text
outputs/checkpoints/{run_name}/last.pt
outputs/checkpoints/{run_name}/best_acc.pt
outputs/checkpoints/{run_name}/best_ece.pt
outputs/checkpoints/{run_name}/best_error_auroc.pt
```

Checkpoint content:

```python
{
    "epoch": epoch,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "best_metrics": best_metrics,
    "config": cfg_dict,
}
```

## 9. Reproducibility

Set:

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
```

## 10. Minimal acceptance criteria

The implementation is considered correct if:

1. CE baseline trains without SAM cache.
2. EDL baseline trains without SAM cache.
3. SAM-EDL training fails with clear error if SAM cache is missing.
4. `precompute_sam_masks.py` creates `.npz` files.
5. SAM-EDL training logs non-zero `sam_best_iou_mean`.
6. Validation reports accuracy, ECE, Brier, NLL, error AUROC.
7. Both ResNet50 and MobileNetV3-Large configs run.

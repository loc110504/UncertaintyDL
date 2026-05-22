# 07 — Experiment Plan and Ablation Specification

## 1. Required experiments

Run 6 core experiments:

| Run name | Backbone | Loss | SAM used |
|---|---|---|---|
| resnet50_ce | ResNet50 | CE | No |
| resnet50_edl | ResNet50 | EDL + KL | No |
| resnet50_sam_edl | ResNet50 | EDL + KL + SAM-Unc | Yes |
| mobilenetv3_ce | MobileNetV3-Large | CE | No |
| mobilenetv3_edl | MobileNetV3-Large | EDL + KL | No |
| mobilenetv3_sam_edl | MobileNetV3-Large | EDL + KL + SAM-Unc | Yes |

## 2. Optional ablations

### 2.1 Random SAM mask target

Select a random valid SAM mask instead of best IoU.

Purpose: verify that improvement comes from meaningful SAM masks.

```yaml
sam_selection: "random"
```

### 2.2 Largest SAM mask target

Select largest valid SAM mask.

Purpose: compare with a simple objectness prior.

```yaml
sam_selection: "largest"
```

### 2.3 CAM-only uncertainty

No SAM mask. Use CAM compactness or CAM entropy as uncertainty target.

Purpose: isolate SAM contribution.

### 2.4 No CAM support

Use only SAM/GT IoU as target:

```math
u_target = 1 - IoU(m^*,g)
```

Purpose: isolate classifier-output/CAM contribution.

### 2.5 CAM-gradient ablation

Default:

```python
cam = cam.detach()
```

Ablation:

```python
cam = cam
```

Purpose: test whether spatial reliability loss should directly influence CAM.

## 3. Recommended hyperparameter sweep

For SAM-EDL:

```yaml
lambda_sam: [0.05, 0.1, 0.5, 1.0]
lambda_kl_max: [0.001, 0.01, 0.1]
```

Start with:

```yaml
lambda_sam: 0.1
lambda_kl_max: 0.001
```

## 4. Main expected results

The SAM-EDL model should ideally:

- keep accuracy similar to CE/EDL
- reduce ECE
- reduce Brier score
- improve error detection AUROC
- improve AURC
- produce higher uncertainty for samples with poor SAM-CAM alignment

## 5. Failure modes to check

### Failure mode 1: SAM masks are empty or poor

Check:

```python
sam_best_iou_mean
```

If too low, reduce `pred_iou_thresh`, increase `max_masks_per_image`, or include more SAM masks.

### Failure mode 2: CAM is noisy at early epochs

Solution:

```yaml
loss:
  sam_warmup_epochs: 3
```

During warmup:

```python
lambda_sam_epoch = 0
```

Then linearly increase to `lambda_sam`.

### Failure mode 3: classifier becomes under-confident

Check:

```python
u_pred_mean
accuracy
ece
```

If uncertainty too high, reduce `lambda_sam` or `lambda_kl`.

### Failure mode 4: target uncertainty is nearly always zero

Check:

```python
u_target_mean
cam_support_mean
```

If `u_target` too low, use a stricter reliability score:

```math
q = IoU(m^*,g) \cdot cam_support \cdot cam_purity
```

where:

```math
cam_purity = \frac{\sum A_y m^*}{\sum m^* + \epsilon}
```

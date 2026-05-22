# 06 — Evaluation and Metrics Specification

## 1. Evaluation script

Create:

```text
scripts/evaluate.py
```

CLI:

```bash
python scripts/evaluate.py \
  --config configs/resnet50_sam_edl.yaml \
  --checkpoint outputs/checkpoints/resnet50_sam_edl/best_error_auroc.pt \
  --split test
```

## 2. Required outputs

Save:

```text
outputs/runs/{run_name}/metrics_test.json
outputs/runs/{run_name}/predictions_test.csv
```

`predictions_test.csv` columns:

```text
image_id,path,label,pred,correct,prob_cat,prob_dog,confidence,uncertainty,nll,brier
```

For CE models:

```python
uncertainty = 1 - confidence
```

For EDL/SAM-EDL:

```python
uncertainty = C / alpha.sum(dim=1)
```

## 3. Classification metrics

Implement:

```python
accuracy
balanced_accuracy
macro_f1
confusion_matrix
```

## 4. Calibration metrics

### NLL

For probability `p`:

```python
nll = -torch.log(p[range(B), labels] + eps)
```

### Brier score

```python
onehot = F.one_hot(labels, num_classes).float()
brier = ((prob - onehot) ** 2).sum(dim=1).mean()
```

### Expected Calibration Error

Implement ECE with 15 bins by default:

```python
def expected_calibration_error(confidence, correct, n_bins=15):
    ece = 0
    for b in bins:
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            acc = correct[mask].float().mean()
            conf = confidence[mask].mean()
            ece += mask.float().mean() * torch.abs(acc - conf)
    return ece
```

## 5. Error detection metrics

Use uncertainty to detect incorrect predictions.

Positive class for detection:

```python
error = 1 - correct
score = uncertainty
```

Metrics:

```python
AUROC_error
AUPR_error
```

Use sklearn if available:

```python
from sklearn.metrics import roc_auc_score, average_precision_score
```

Handle degenerate case where all predictions are correct or all wrong.

## 6. Risk-coverage curve

Sort samples by increasing uncertainty.

For coverage `k/N`:

```python
risk = 1 - accuracy_on_accepted_samples
```

Compute AURC:

```python
aurc = mean(risk over coverages)
```

Save curve:

```text
outputs/runs/{run_name}/risk_coverage_test.csv
```

## 7. SAM spatial diagnostics

For SAM-EDL only, also report:

```python
sam_best_iou_mean
sam_best_iou_median
cam_support_mean
u_target_mean
corr_uncertainty_with_error
corr_uncertainty_with_1_minus_sam_iou
```

## 8. Expected comparison table

At the end, create:

```text
outputs/runs/summary.csv
```

Rows:

```text
resnet50_ce
resnet50_edl
resnet50_sam_edl
mobilenetv3_ce
mobilenetv3_edl
mobilenetv3_sam_edl
```

Columns:

```text
accuracy, macro_f1, ece, nll, brier, error_auroc, error_aupr, aurc
```

Primary claim should be based on uncertainty metrics, not only accuracy.

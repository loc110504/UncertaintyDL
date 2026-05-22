# 00 — Method Overview Specification

## 1. Goal

Implement a clean baseline for:

**SAM-Guided Evidential Uncertainty Estimation in Image Classification**

The method trains an image classifier for binary dog/cat classification while learning an evidential uncertainty score. A frozen SAM model provides object-level spatial priors. The uncertainty loss encourages the classifier to output low uncertainty when the classifier's class activation is spatially supported by a good SAM object mask, and high uncertainty otherwise.

## 2. Main experiment question

Does a SAM-guided spatial reliability target improve uncertainty quality for dog/cat classification compared with:

1. Standard cross entropy classifier
2. Evidential classifier without SAM
3. SAM-guided evidential classifier

## 3. Dataset

Use Oxford-IIIT Pet via Torchvision:

- `split="trainval"` for training/validation split
- `split="test"` for testing
- `target_types=["binary-category", "segmentation"]`

The segmentation trimap is used in this proof-of-concept to extract a foreground pet mask and to select the SAM proposal with maximum IoU. This makes the initial baseline stable and easy to debug.

## 4. Backbones

Implement both:

- `resnet50`
- `mobilenet_v3_large`

Both should use ImageNet pretrained weights by default.

## 5. Model output types

### 5.1 CE baseline

Output:

```python
logits: Tensor[B, C]
```

Loss:

```math
\mathcal{L}_{ce} = CE(logits, y)
```

### 5.2 Evidential baseline

Output:

```python
evidence: Tensor[B, C]
alpha: Tensor[B, C]
prob: Tensor[B, C]
uncertainty: Tensor[B]
features: Tensor[B, D, h, w]
```

Loss:

```math
\mathcal{L}_{edl} + \lambda_{kl}\mathcal{L}_{kl}
```

### 5.3 SAM-guided evidential baseline

Same output as evidential baseline plus CAM:

```python
cam_y: Tensor[B, 1, H, W]
```

Loss:

```math
\mathcal{L}_{edl}
+
\lambda_{sam}\mathcal{L}_{sam-unc}
+
\lambda_{kl}\mathcal{L}_{kl}
```

## 6. Important design decision

The implementation must **not backpropagate through SAM**. SAM is used as a frozen mask proposal generator only. SAM masks should be cached before training.

## 7. Recommended implementation order

1. Implement dataset and transforms.
2. Implement CE classifier for ResNet50 and MobileNetV3.
3. Train CE baseline.
4. Implement evidential head and EDL losses.
5. Train EDL baseline.
6. Add SAM mask precomputation script.
7. Add SAM cache loader.
8. Add mask selection and SAM-guided uncertainty loss.
9. Train SAM-EDL method.
10. Add evaluation and visualizations.

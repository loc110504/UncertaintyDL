# 03 — Model and CAM Specification

## 1. Goal

Implement ResNet50 and MobileNetV3-Large classifiers that expose:

- final convolutional feature map
- class logits/evidence
- CAM for a specified class

The CAM should be computed from the final feature map and the final linear classifier weights. This avoids expensive Grad-CAM during training.

## 2. Model builder

Create:

```text
src/models/classifier.py
```

Required function:

```python
def build_classifier(
    backbone_name: str,
    num_classes: int,
    pretrained: bool,
    output_type: str,  # "ce" or "edl"
) -> nn.Module:
    pass
```

Backbones:

```python
"resnet50"
"mobilenet_v3_large"
```

## 3. Unified classifier interface

Forward should return a dictionary.

### CE output

```python
{
    "features": Tensor[B, D, h, w],
    "logits": Tensor[B, C],
    "prob": Tensor[B, C],
}
```

### EDL output

```python
{
    "features": Tensor[B, D, h, w],
    "logits": Tensor[B, C],       # raw output before evidence activation
    "evidence": Tensor[B, C],
    "alpha": Tensor[B, C],
    "prob": Tensor[B, C],
    "uncertainty": Tensor[B],
}
```

## 4. Evidence activation

Use:

```python
evidence = F.softplus(logits)
alpha = evidence + 1.0
S = alpha.sum(dim=1, keepdim=True)
prob = alpha / S
uncertainty = num_classes / S.squeeze(1)
```

Do not use ReLU for the first implementation because zero gradients can be problematic.

## 5. ResNet50 implementation

Use torchvision pretrained weights when requested.

Implementation plan:

```python
from torchvision.models import resnet50, ResNet50_Weights

weights = ResNet50_Weights.DEFAULT if pretrained else None
base = resnet50(weights=weights)

self.stem_to_layer4 = nn.Sequential(
    base.conv1, base.bn1, base.relu, base.maxpool,
    base.layer1, base.layer2, base.layer3, base.layer4
)

self.pool = nn.AdaptiveAvgPool2d((1, 1))
self.classifier = nn.Linear(2048, num_classes)
```

Forward:

```python
features = self.stem_to_layer4(x)
pooled = self.pool(features).flatten(1)
logits = self.classifier(pooled)
```

## 6. MobileNetV3-Large implementation

Use torchvision pretrained weights when requested.

Implementation plan:

```python
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
base = mobilenet_v3_large(weights=weights)

self.features = base.features
self.pool = nn.AdaptiveAvgPool2d((1, 1))
```

Obtain `last_channel` by dummy forward or from the final feature channel count.

Robust implementation:

```python
with torch.no_grad():
    dummy = torch.zeros(1, 3, 224, 224)
    D = self.features(dummy).shape[1]
self.classifier = nn.Linear(D, num_classes)
```

## 7. CAM function

Create:

```text
src/models/cam.py
```

Required function:

```python
def class_activation_map(
    features: torch.Tensor,          # [B, D, h, w]
    classifier_weight: torch.Tensor, # [C, D]
    labels: torch.Tensor,            # [B]
    out_size: Tuple[int, int],
    normalize: bool = True,
    relu: bool = True,
) -> torch.Tensor:
    # returns CAM [B, 1, H, W]
    pass
```

Formula:

```math
A_y(u,v) = ReLU\left(\sum_d W_{y,d} F_d(u,v)\right)
```

Implementation:

```python
W_y = classifier_weight[labels]              # [B, D]
cam = (features * W_y[:, :, None, None]).sum(dim=1, keepdim=True)
if relu:
    cam = F.relu(cam)
cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)
if normalize:
    cam_min = cam.flatten(1).min(dim=1)[0].view(B,1,1,1)
    cam_max = cam.flatten(1).max(dim=1)[0].view(B,1,1,1)
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-6)
```

## 8. Important training detail

For SAM-guided uncertainty loss, compute CAM and reliability target with:

```python
cam_for_target = cam.detach()
```

This ensures the SAM uncertainty loss mainly supervises evidential uncertainty magnitude, not the CAM itself. Later experiments can enable CAM gradients as ablation.

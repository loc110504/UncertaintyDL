from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    ResNet50_Weights,
    mobilenet_v3_large,
    resnet50,
)


class CAMClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        pretrained: bool,
        output_type: str,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.output_type = output_type

        if backbone_name == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            base = resnet50(weights=weights)
            self.feature_extractor = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
            feature_dim = 2048
        elif backbone_name == "mobilenet_v3_large":
            weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            base = mobilenet_v3_large(weights=weights)
            self.feature_extractor = base.features
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224)
                feature_dim = self.feature_extractor(dummy).shape[1]
        else:
            raise ValueError(f"Unsupported backbone_name={backbone_name}")

        if output_type not in {"ce", "edl"}:
            raise ValueError(f"Unsupported output_type={output_type}")

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.feature_extractor(image)
        pooled = self.pool(features).flatten(1)
        logits = self.classifier(pooled)

        output = {
            "features": features,
            "logits": logits,
        }

        if self.output_type == "ce":
            output["prob"] = F.softmax(logits, dim=1)
            return output

        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=1, keepdim=True)
        output["evidence"] = evidence
        output["alpha"] = alpha
        output["prob"] = alpha / strength
        output["uncertainty"] = self.num_classes / strength.squeeze(1)
        return output


def build_classifier(
    backbone_name: str,
    num_classes: int,
    pretrained: bool,
    output_type: str,
) -> nn.Module:
    return CAMClassifier(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
        output_type=output_type,
    )

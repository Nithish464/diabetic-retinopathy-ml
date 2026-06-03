"""
EfficientNet-B4 model for diabetic retinopathy detection.
Uses timm library for pretrained weights.
"""

import torch
import torch.nn as nn
import timm
from loguru import logger


class RetinopathyModel(nn.Module):
    """
    EfficientNet-B4 fine-tuned for 5-class retinopathy detection.
    EfficientNet chosen over ResNet for:
    - Better accuracy at same model size
    - Compound scaling (depth + width + resolution)
    - State-of-art on medical imaging tasks
    """

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
            global_pool="avg",
        )
        in_features = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.SieLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

        logger.info(f"Model: EfficientNet-B4 | Params: {sum(p.numel() for p in self.parameters()):,}")

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

    def get_features(self, x):
        """Get feature maps for Grad-CAM."""
        return self.backbone.forward_features(x)


def get_model(num_classes: int = 5, pretrained: bool = True) -> RetinopathyModel:
    return RetinopathyModel(num_classes=num_classes, pretrained=pretrained)

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNetFlattenBaseline(nn.Module):
    def __init__(
        self,
        sequence_length: int = 8,
        num_classes: int = 2,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = backbone.fc.in_features
        self.sequence_length = sequence_length

        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(sequence_length * self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: [B, T, 3, H, W]
        b, t, c, h, w = x.shape

        x = x.reshape(b * t, c, h, w)
        features = self.feature_extractor(x)      # [B*T, 512, 1, 1]
        features = features.reshape(b, t, -1)     # [B, T, 512]
        features = features.reshape(b, -1)        # [B, T*512]

        return self.classifier(features)
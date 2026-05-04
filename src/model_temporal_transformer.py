import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        sequence_length=8,
        feature_dim=512,
        d_model=256,
        num_heads=4,
        num_layers=2,
        num_classes=2,
        freeze_backbone=True,
        dropout=0.3,
    ):
        super().__init__()

        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = backbone.fc.in_features
        self.sequence_length = sequence_length

        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.feature_proj = nn.Linear(self.feature_dim, d_model)

        self.pos_embedding = nn.Parameter(
            torch.randn(1, sequence_length, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: [B, T, 3, H, W]
        b, t, c, h, w = x.shape

        x = x.reshape(b * t, c, h, w)

        features = self.feature_extractor(x)      # [B*T, 512, 1, 1]
        features = features.reshape(b, t, -1)     # [B, T, 512]

        features = self.feature_proj(features)    # [B, T, d_model]
        features = features + self.pos_embedding[:, :t, :]

        encoded = self.transformer(features)      # [B, T, d_model]

        pooled = encoded.mean(dim=1)              # temporal pooling

        logits = self.classifier(pooled)
        return logits
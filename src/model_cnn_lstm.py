import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class CNNLSTM(nn.Module):
    def __init__(
        self,
        hidden_dim=256,
        num_layers=1,
        num_classes=2,
        freeze_backbone=True,
        dropout=0.3,
    ):
        super().__init__()

        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = backbone.fc.in_features  # 512

        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        # x: [B, T, 3, H, W]
        b, t, c, h, w = x.shape

        x = x.reshape(b * t, c, h, w)

        with torch.set_grad_enabled(self.feature_extractor.training):
            features = self.feature_extractor(x)

        features = features.reshape(b, t, self.feature_dim)

        lstm_out, (h_n, c_n) = self.lstm(features)

        # last hidden state from final LSTM layer
        final_hidden = h_n[-1]

        logits = self.classifier(final_hidden)
        return logits
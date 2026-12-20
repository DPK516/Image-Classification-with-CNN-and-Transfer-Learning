"""Model definitions: a from-scratch CNN and a fine-tunable ResNet18."""

import torch.nn as nn
from torchvision import models


class BaselineCNN(nn.Module):
    """Three convolutional blocks followed by a two-layer classifier.

    Each block is Conv-(BatchNorm)-ReLU twice, then max-pooling, which halves
    the spatial size: 32 -> 16 -> 8 -> 4. BatchNorm and dropout can be
    switched off to run the ablation experiments.
    """

    def __init__(self, num_classes: int = 10, use_batchnorm: bool = True, dropout: float = 0.4):
        super().__init__()

        def conv_block(c_in: int, c_out: int) -> nn.Sequential:
            layers = []
            for i in range(2):
                layers.append(nn.Conv2d(c_in if i == 0 else c_out, c_out, kernel_size=3,
                                        padding=1, bias=not use_batchnorm))
                if use_batchnorm:
                    layers.append(nn.BatchNorm2d(c_out))
                layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """ResNet18 with its final layer replaced for `num_classes` outputs."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(cfg: dict) -> nn.Module:
    if cfg["model"] == "cnn":
        return BaselineCNN(use_batchnorm=cfg["use_batchnorm"], dropout=cfg["dropout"])
    if cfg["model"] == "resnet18":
        return build_resnet18(pretrained=cfg["pretrained"])
    raise ValueError(f"Unknown model type: {cfg['model']}")

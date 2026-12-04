"""CNN models for cry classification."""
import torch.nn as nn

CLASSES = ["hungry", "tired", "pain", "burp"]


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    """Small CNN on (1, n_mels, frames) log-mel inputs."""

    def __init__(self, n_classes=len(CLASSES), dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32), conv_block(32, 64),
            conv_block(64, 128), conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))

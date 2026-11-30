"""Lightweight 2-block Convolutional Neural Network for handwritten character recognition."""

import torch
import torch.nn as nn

from src import config


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Create a Conv2d -> ReLU -> MaxPool2d feature extraction block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class HandwrittenCNN(nn.Module):
    """Two-block CNN classifier for 28x28 grayscale handwritten characters.

    Architecture:
        - Block 1: Conv2d(1 -> 32, 3x3, pad=1) -> ReLU -> MaxPool2d(2x2)
        - Block 2: Conv2d(32 -> 64, 3x3, pad=1) -> ReLU -> MaxPool2d(2x2)
        - Classifier: Flatten -> Linear(64*7*7 -> 128) -> ReLU -> Dropout -> Linear(128 -> num_classes)
    """

    def __init__(
        self,
        num_classes: int | None = None,
        dropout_rate: float | None = None,
    ) -> None:
        """Initialize the CNN layers.

        Args:
            num_classes: Number of output classes (10 for MNIST, 26 for EMNIST letters).
                Defaults to ``config.NUM_CLASSES``.
            dropout_rate: Dropout probability in the classifier head.
                Defaults to ``config.DROPOUT_RATE``.
        """
        super().__init__()
        out_classes = num_classes if num_classes is not None else config.NUM_CLASSES
        dropout = dropout_rate if dropout_rate is not None else config.DROPOUT_RATE

        self.features = nn.Sequential(
            _conv_block(1, 32),
            _conv_block(32, 64),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, out_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass on a batch of ``(B, 1, 28, 28)`` images."""
        x = self.features(x)
        return self.classifier(x)

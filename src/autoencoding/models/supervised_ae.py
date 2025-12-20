from __future__ import annotations

import torch
from torch import nn

from .ae import CIFARAutoencoder


class CIFARLabelAutoencoder(CIFARAutoencoder):
    """
    Supervised Autoencoder (Label-AE).
    Inherits ResNet-based Encoder/Decoder from CIFARAutoencoder.
    Adds a linear classifier head on top of the latent space.
    """

    def __init__(self, latent_dim: int, num_classes: int = 10) -> None:
        super().__init__(latent_dim=latent_dim)
        self.num_classes = int(num_classes)
        
        # Classifier head: z -> logits
        self.classifier = nn.Sequential(
            nn.Linear(self.latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_classes)
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Reuse parent's encode/decode
        enc = self.encode(x)  # {"z": ...}
        z = enc["z"]
        x_hat = self.decode(z)
        
        # Auxiliary classification
        logits = self.classifier(z)
        
        return {"x_hat": x_hat, "z": z, "logits": logits}

from __future__ import annotations

import torch
from torch import nn


class CIFARAutoencoder(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim 必须是正整数")

        self.latent_dim = int(latent_dim)

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.to_z = nn.Linear(256 * 4 * 4, self.latent_dim)

        self.from_z = nn.Linear(self.latent_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        h = h.flatten(1)
        z = self.to_z(h)
        return {"z": z}

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_z(z)
        h = h.view(z.shape[0], 256, 4, 4)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        enc = self.encode(x)
        x_hat = self.decode(enc["z"])
        return {"x_hat": x_hat, **enc}


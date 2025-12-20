from __future__ import annotations

import torch
from torch import nn

from .common import ResNetBlock


class CIFARVariationalAutoencoder(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim 必须是正整数")

        self.latent_dim = int(latent_dim)

        # --- Encoder ---
        # Input: [B, 3, 32, 32]
        self.encoder_net = nn.Sequential(
            # Init: 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Stage 1: 32 -> 64 (Down 16x16)
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResNetBlock(64, 64),

            # Stage 2: 64 -> 128 (Down 8x8)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResNetBlock(128, 128),

            # Stage 3: 128 -> 256 (Down 4x4)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            ResNetBlock(256, 256),
        )

        self.to_mu = nn.Linear(256 * 4 * 4, self.latent_dim)
        self.to_logvar = nn.Linear(256 * 4 * 4, self.latent_dim)
        self.logvar_min = -10.0
        self.logvar_max = 10.0

        # --- Decoder ---
        self.from_z = nn.Linear(self.latent_dim, 256 * 4 * 4)
        
        self.decoder_net = nn.Sequential(
            # Stage 3: 256 -> 128 (Up 8x8)
            ResNetBlock(256, 256),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Stage 2: 128 -> 64 (Up 16x16)
            ResNetBlock(128, 128),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Stage 1: 64 -> 32 (Up 32x32)
            ResNetBlock(64, 64),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Final: 32 -> 3
            ResNetBlock(32, 32),
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder_net(x)
        h = h.flatten(1)
        mu = self.to_mu(h)
        logvar = self.to_logvar(h).clamp(self.logvar_min, self.logvar_max)
        z = self.reparameterize(mu, logvar)
        return {"z": z, "mu": mu, "logvar": logvar}

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_z(z)
        h = h.view(z.shape[0], 256, 4, 4)
        return self.decoder_net(h)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        enc = self.encode(x)
        x_hat = self.decode(enc["z"])
        return {"x_hat": x_hat, **enc}

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import eval_split, standardize_infer, standardize_train


class MLPProbe(nn.Module):
    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    clip: float,
    lr: float,
    batch_size: int,
    epochs: int,
    dropout: float,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xn, scaler = standardize_train(X_train, clip=clip)
    X_train_t = torch.from_numpy(Xn.astype(np.float32))
    y_train_t = torch.from_numpy(y_train.astype(np.int64))
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    model = MLPProbe(dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu())
        if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            print(f"[MLP] epoch {epoch}/{epochs} loss={total_loss/len(train_loader):.4f}")

    def predict_np(X: np.ndarray) -> np.ndarray:
        Xs = standardize_infer(X, scaler, clip=clip)
        xt = torch.from_numpy(Xs.astype(np.float32)).to(device)
        with torch.no_grad():
            logits = model(xt)
            pred = logits.argmax(dim=1).cpu().numpy()
        return pred

    print(f"[MLP] lr={lr} epochs={epochs} batch_size={batch_size} dropout={dropout} clip={clip} device={device}")
    eval_split("train", X_train, y_train, predict_np)
    for name, (X, y) in splits.items():
        eval_split(name, X, y, predict_np)



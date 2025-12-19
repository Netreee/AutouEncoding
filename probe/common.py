from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


def load_latents(npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load latents npz with fields Z, y."""
    if not npz_path.exists():
        raise FileNotFoundError(f"latent 文件不存在：{npz_path}")
    data = np.load(npz_path)
    if "Z" not in data or "y" not in data:
        raise ValueError(f"latent 文件字段缺失（需要 Z 与 y）：{npz_path}")
    Z = np.asarray(data["Z"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int64)
    if Z.ndim != 2 or y.ndim != 1 or Z.shape[0] != y.shape[0]:
        raise ValueError(f"latent 文件形状错误：Z={Z.shape} y={y.shape}")
    return Z, y


def standardize_train(X: np.ndarray, *, clip: float) -> tuple[np.ndarray, StandardScaler]:
    X = X.astype(np.float64, copy=False)
    if clip > 0:
        X = np.clip(X, -clip, clip)
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xn = scaler.fit_transform(X)
    return Xn, scaler


def standardize_infer(X: np.ndarray, scaler: StandardScaler, *, clip: float) -> np.ndarray:
    X = X.astype(np.float64, copy=False)
    if clip > 0:
        X = np.clip(X, -clip, clip)
    return scaler.transform(X)


def eval_split(name: str, X: np.ndarray, y: np.ndarray, predict_fn: Callable[[np.ndarray], np.ndarray]) -> None:
    pred = predict_fn(X)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    print(f"[{name}] accuracy={acc:.4f} | macro_f1={f1:.4f}")



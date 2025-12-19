from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Latents:
    Z: np.ndarray  # [N, latent_dim]
    y: np.ndarray  # [N]


def collect_latents(
    dataloader: DataLoader[tuple[torch.Tensor, int]],
    model: torch.nn.Module,
    latent_key: str,
    *,
    device: torch.device,
) -> Latents:
    model.eval()

    zs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            out = model(x)
            if latent_key not in out:
                raise KeyError(f"模型输出中不存在 latent_key={latent_key!r}")
            z = out[latent_key]
            if z.ndim != 2:
                raise ValueError(f"latent 形状错误：期望 [B, latent_dim]，实际={tuple(z.shape)}")
            zs.append(z.detach().cpu().numpy().astype(np.float32, copy=False))
            ys.append(np.asarray(y, dtype=np.int64))

    Z = np.concatenate(zs, axis=0) if zs else np.zeros((0, 0), dtype=np.float32)
    y_arr = np.concatenate(ys, axis=0) if ys else np.zeros((0,), dtype=np.int64)
    return Latents(Z=Z, y=y_arr)


def save_latents_npz(path: Path, latents: Latents) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, Z=latents.Z, y=latents.y)
    logger.info("latents 已保存：%s", str(path))


def load_latents_npz(path: Path) -> Latents:
    if not path.exists():
        raise FileNotFoundError(f"latent 文件不存在：{str(path)!r}")
    data = np.load(path)
    if "Z" not in data or "y" not in data:
        raise ValueError(f"latent 文件字段缺失：{str(path)!r}，期望包含 Z 与 y")
    Z = np.asarray(data["Z"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int64)
    if Z.ndim != 2 or y.ndim != 1 or Z.shape[0] != y.shape[0]:
        raise ValueError(f"latent 文件形状错误：Z={Z.shape} y={y.shape}")
    return Latents(Z=Z, y=y)


def sample_per_class(Z: np.ndarray, y: np.ndarray, n_per_class: int, seed: int) -> Latents:
    if Z.ndim != 2 or y.ndim != 1 or Z.shape[0] != y.shape[0]:
        raise ValueError("sample_per_class 输入形状错误：期望 Z=[N,D], y=[N]")
    if n_per_class <= 0:
        raise ValueError("n_per_class 必须为正整数")

    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for c in range(10):
        idx = np.nonzero(y == c)[0]
        if idx.shape[0] < n_per_class:
            raise ValueError(f"类别 {c} 样本数不足：需要 {n_per_class}，实际 {idx.shape[0]}")
        chosen = rng.choice(idx, size=n_per_class, replace=False)
        picked.extend([int(i) for i in chosen])

    picked = np.array(picked, dtype=np.int64)
    return Latents(Z=Z[picked], y=y[picked])


@dataclass(frozen=True)
class Centroids:
    centroids: np.ndarray  # [10, latent_dim]
    counts: dict[int, int]


def compute_centroids(Z: np.ndarray, y: np.ndarray, *, num_classes: int = 10) -> Centroids:
    if Z.ndim != 2 or y.ndim != 1 or Z.shape[0] != y.shape[0]:
        raise ValueError("compute_centroids 输入形状错误：期望 Z=[N,D], y=[N]")
    if num_classes <= 0:
        raise ValueError("num_classes 必须为正整数")

    sums = np.zeros((num_classes, Z.shape[1]), dtype=np.float64)
    counts: dict[int, int] = {c: 0 for c in range(num_classes)}
    if len(Z) != len(y):
        raise ValueError(f"Z 和 y 长度不一致：Z={len(Z)}, y={len(y)}")
    for zi, yi in zip(Z, y):
        c = int(yi)
        if c < 0 or c >= num_classes:
            raise ValueError(f"标签越界：{c}，期望在 [0,{num_classes-1}]")
        sums[c] += zi.astype(np.float64, copy=False)
        counts[c] += 1

    if any(v <= 0 for v in counts.values()):
        raise ValueError("存在样本数为 0 的类别，无法计算 centroid")

    centroids = np.zeros_like(sums, dtype=np.float32)
    for c in range(num_classes):
        centroids[c] = (sums[c] / float(counts[c])).astype(np.float32, copy=False)

    return Centroids(centroids=centroids, counts=counts)


def save_centroids(paths_centroids: Path, paths_counts: Path, centroids: Centroids) -> None:
    np.save(paths_centroids, centroids.centroids)
    with paths_counts.open("w", encoding="utf-8") as f:
        json.dump({str(k): int(v) for k, v in centroids.counts.items()}, f, ensure_ascii=False, indent=2)
    logger.info("centroids 已保存：%s", str(paths_centroids))
    logger.info("centroid_counts 已保存：%s", str(paths_counts))
